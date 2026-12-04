"""G-SELECT arm identity: which experimental arm a support belongs to, and the provenance that proves it.

Arms: ``importance`` (top-k S2 support of one calibration subset), ``low`` (bottom-k of the same scores, optional arm C)
and ``random`` (OCFDA's own aligned draw for a declared seed). A support's channel set alone does not identify its
arm, so training takes the arm and the support's manifest explicitly; ``support_provenance`` checks that the manifest
binds this exact support (by hash) to that arm and returns the record kept in checkpoint metadata.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from ..graft.support_format import read_support, support_sha256, write_support

ARMS = ("importance", "random", "low")
SCORE_MANIFEST_FORMAT = "h01-score-manifest-v1"
RANDOM_MANIFEST_FORMAT = "h01-random-support-manifest-v1"
ARM_SELECTION = {"importance": "top", "low": "bottom"}


def method_name(arm: str) -> str:
    if arm not in ARMS:
        raise ValueError(f"arm must be one of {ARMS}, got {arm!r}")
    return f"h01-{arm}"


def _manifest_sha256(manifest: Mapping[str, Any]) -> str:
    return hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def random_support(seed: int, *, num_layers: int, hidden_size: int, intermediate_size: int, k: int) -> tuple[dict, dict]:
    """The aligned random support OCFDA itself draws for ``seed``, and its random-arm manifest."""

    from ..graft.support_format import canonical_support
    from ..graft.ocfda import generate_supports

    drawn = generate_supports(intermediate_size=intermediate_size, num_layers=num_layers, k=k, geometry="aligned",
                              support_seed=int(seed))
    payload = canonical_support(drawn, num_layers=num_layers, hidden_size=hidden_size,
                                intermediate_size=intermediate_size, k=k, geometry="aligned")
    manifest = {"format": RANDOM_MANIFEST_FORMAT, "arm": "random", "seed": int(seed),
                "generator": "fine_tuning.ocfda.generate_supports(geometry='aligned')",
                "num_layers": num_layers, "hidden_size": hidden_size, "intermediate_size": intermediate_size, "k": k,
                "support_sha256": support_sha256(payload)}
    return payload, manifest


def write_random_support(output_dir: str | Path, seed: int, **shape: int) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload, manifest = random_support(seed, **shape)
    write_support(output_dir / "support.json", payload)
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def support_provenance(arm: str, payload: Mapping[str, Any], manifest: Mapping[str, Any],
                       scores: str | Path | None = None) -> dict[str, Any]:
    """Check that ``manifest`` binds ``payload`` to ``arm``; return the provenance record for checkpoint metadata.

    For a scored arm, ``scores`` (the scores.pt the manifest hashes) additionally proves the support is its selection."""

    method_name(arm)
    digest = support_sha256(payload)
    if manifest.get("support_sha256") != digest:
        raise ValueError(f"support manifest names support {manifest.get('support_sha256')}, file is {digest}")
    record: dict[str, Any] = {"arm": arm, "support_sha256": digest, "support_manifest_sha256": _manifest_sha256(manifest),
                              "support_manifest_format": manifest.get("format")}
    if arm == "random":
        if manifest.get("format") != RANDOM_MANIFEST_FORMAT or manifest.get("arm") != "random":
            raise ValueError("the random arm requires a random-support manifest")
        regenerated, _ = random_support(manifest["seed"], num_layers=payload["num_layers"],
                                        hidden_size=payload["hidden_size"],
                                        intermediate_size=payload["intermediate_size"], k=payload["k"])
        if support_sha256(regenerated) != digest:
            raise ValueError("the random support does not match OCFDA's draw for its declared seed")
        record["seed"] = int(manifest["seed"])
        return record
    if manifest.get("format") != SCORE_MANIFEST_FORMAT:
        raise ValueError(f"the {arm} arm requires a scoring manifest")
    meta = manifest.get("metadata", {})
    if meta.get("selection") != ARM_SELECTION[arm]:
        raise ValueError(f"the {arm} arm requires selection={ARM_SELECTION[arm]!r}, manifest has {meta.get('selection')!r}")
    calibration = meta.get("calibration")
    if not isinstance(calibration, Mapping) or not {"manifest_sha256", "unit", "unit_sha256"} <= set(calibration):
        raise ValueError(f"the {arm} arm requires a support scored from a hashed calibration unit")
    record.update(scores_sha256=manifest.get("scores_sha256"),
                  calibration={key: calibration[key] for key in ("manifest_sha256", "unit", "unit_sha256")})
    if scores is not None:
        record["scores_verified"] = _verify_scored_support(arm, payload, manifest, scores)
    return record


def _verify_scored_support(arm: str, payload: Mapping[str, Any], manifest: Mapping[str, Any], scores_path: Path) -> bool:
    """The support must be the top/bottom-k selection of the scores file its manifest names (CPU, no model)."""

    import torch

    from .importance_scorer import select_supports

    if hashlib.sha256(Path(scores_path).read_bytes()).hexdigest() != manifest.get("scores_sha256"):
        raise ValueError(f"{scores_path} does not match the scoring manifest's scores_sha256")
    scores = torch.load(scores_path, map_location="cpu", weights_only=True)
    if not isinstance(scores, torch.Tensor):
        raise ValueError(f"{scores_path} does not hold a scores tensor")
    derived = select_supports(scores if ARM_SELECTION[arm] == "top" else -scores, k=payload["k"],
                              num_layers=payload["num_layers"], hidden_size=payload["hidden_size"],
                              intermediate_size=payload["intermediate_size"], geometry="aligned")
    if support_sha256(derived) != support_sha256(payload):
        raise ValueError(f"the {arm} support is not the {ARM_SELECTION[arm]}-k selection of its recorded scores")
    return True


CUSTODY_KEYS = ("manifest_sha256", "unit", "unit_sha256", "validation", "source_sha256")


def verify_calibration_custody(record: Mapping[str, Any], calibration_manifest: str | Path,
                               split: tuple[int, int] | None = None) -> dict[str, Any]:
    """Bind a scored record to the calibration manifest its scores came from.

    Any unit the manifest custodies is structurally valid here: the pool, a subset, the diagnostic set, an n-curve draw.
    Which units an experiment may use is the experiment's declaration (PROTOCOL), not SELECT's. The reserve is never
    materialized, so no support can come from it. Adds the unit's custody and the split the pool excludes. ``split``
    = (size, seed), when given, is the split the caller's protocol declares and the manifest must record."""

    from .calibration import manifest_sha256, manifest_split, read_manifest

    calibration = dict(record.get("calibration") or {})
    manifest = read_manifest(calibration_manifest, split=split)
    if manifest_sha256(manifest) != calibration.get("manifest_sha256"):
        raise ValueError(f"{calibration_manifest} is not the calibration manifest the scores were taken from")
    unit = calibration.get("unit")
    if unit not in manifest["units"] or unit == "reserve":
        raise ValueError(f"calibration unit {unit!r} is not a materializable unit of {calibration_manifest}")
    if manifest["unit_sha256"][unit] != calibration.get("unit_sha256"):
        raise ValueError(f"calibration unit {unit!r} hash does not match {calibration_manifest}")
    calibration.update(validation=manifest_split(manifest), source_sha256=manifest["source"]["sha256"])
    return dict(record, calibration=calibration, custody_verified=True)


def check_record(arm: str, record: Any) -> None:
    """Structural check of a provenance record handed to train() (the CLI path builds it with support_provenance and,
    for a scored arm, verify_calibration_custody)."""

    ok = isinstance(record, Mapping) and record.get("arm") == arm and isinstance(record.get("support_sha256"), str) \
        and len(record["support_sha256"]) == 64
    if ok and arm == "random":
        ok = record.get("support_manifest_format") == RANDOM_MANIFEST_FORMAT and type(record.get("seed")) is int
    elif ok:
        calibration = record.get("calibration")
        ok = record.get("support_manifest_format") == SCORE_MANIFEST_FORMAT and record.get("scores_verified") is True \
            and record.get("custody_verified") is True and isinstance(calibration, Mapping) \
            and set(CUSTODY_KEYS) <= set(calibration) and isinstance(calibration["validation"], Mapping) \
            and {"size", "split_seed", "indices_sha256"} <= set(calibration["validation"])
    if not ok:
        raise ValueError(f"H01-GSELECT requires a complete support provenance record for the {arm!r} arm")


def load_support_with_provenance(arm: str, support_json: str | Path, support_manifest: str | Path,
                                 calibration_manifest: str | Path | None = None,
                                 split: tuple[int, int] | None = None) -> tuple[dict, dict]:
    """The file path train_arm uses. A scored arm's scores.pt (written beside its manifest by select_support) is verified,
    and with ``calibration_manifest`` so is its calibration custody (``split``: the split the caller declares)."""

    payload = read_support(support_json)
    manifest = json.loads(Path(support_manifest).read_text(encoding="utf-8"))
    scores = None if arm == "random" else Path(support_manifest).with_name("scores.pt")
    if scores is not None and not scores.is_file():
        raise ValueError(f"the {arm} arm requires the scores file {scores} named by its scoring manifest")
    record = support_provenance(arm, payload, manifest, scores=scores)
    if arm != "random" and calibration_manifest is not None:
        record = verify_calibration_custody(record, calibration_manifest, split=split)
    return payload, record


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Write a random-arm support and its manifest (CPU, no model).")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--num-layers", type=int, default=16)
    parser.add_argument("--hidden-size", type=int, default=2048)
    parser.add_argument("--intermediate-size", type=int, default=8192)
    parser.add_argument("--k", type=int, default=57)
    args = parser.parse_args()
    manifest = write_random_support(args.output_dir, args.seed, num_layers=args.num_layers,
                                    hidden_size=args.hidden_size, intermediate_size=args.intermediate_size, k=args.k)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
