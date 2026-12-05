"""G-SELECT checkpoints: provenance and scientific qualification, kept apart from reading.

Three responsibilities (owner D2, 2026-12-04):
  reading        ``fine_tuning.train.checkpoints.load_checkpoint``. Unchanged here; its existing G-SELECT admission
                 (``_validate_gselect_metadata``) is not widened, so no historical checkpoint is newly refused.
  provenance     ``provenance_report``: which provenance a checkpoint's metadata actually carries. A field that is not
                 there is reported as missing; it is never filled in or assumed.
  qualification  ``qualify``: whether that evidence satisfies one declared scientific contract. Missing evidence or a
                 criterion the contract does not declare gives ``insufficient_evidence``, never ``qualified``.
New checkpoints: ``train()`` refuses to write G-SELECT metadata that lacks a field of ``required_fields`` (missing_required).

Evidence (owner O2a): every field qualification reads is a claim the training process wrote. ``qualify(..., files=...)``
names the files that can settle those claims independently (``FILES``; see ``EVIDENCE`` for which check covers which
field), and every report then carries ``evidence``: ``verified`` when a file check ran and agreed, ``declared`` when the
field is metadata only or a file check disagreed (a disagreement is also a mismatch), ``missing`` when the field is
absent. A contract may declare ``require_verified``: a field that must be verified rather than declared, otherwise the
verdict is ``insufficient_evidence`` and the field is listed under ``unverified``. ``GSELECT_CONTRACT`` declares none.
No model, tokenizer or GPU is loaded by qualification; ``scores_verified`` is the one check that reads tensors (a CPU
``scores.pt``), and the checkpoint check reads only the stored support index buffers.

  python -m fine_tuning.selection.qualification CHECKPOINT_DIR [--split SIZE SEED] [--unit U ...] [--k K]
      [--support-json FILE] [--support-manifest FILE] [--scores FILE] [--calibration-manifest FILE] [--no-checkpoint]
reads metadata files only (no model, no tokenizer) and prints the report, the evidence map and the verdict.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Mapping, Sequence

from ..protocol.b1_constants import B1_OCFDA_K
from .constants import GSELECT_PROTOCOL, GSELECT_VAL_SET_SIZE, GSELECT_VAL_SPLIT_SEED

METADATA_NAME = "supertuning_config.json"  # fine_tuning.train.checkpoints.METADATA_NAME

# The contract the frozen G-SELECT admission encodes today. k=57 is that historical protocol's value (it is B1's k); another
# contract declares its own. Admissible calibration units are not declared by this contract: an experiment declares
# them (owner D1), so a contract without them cannot qualify a scored checkpoint.
GSELECT_CONTRACT: dict[str, Any] = {"protocol": GSELECT_PROTOCOL, "validation_split": (GSELECT_VAL_SET_SIZE, GSELECT_VAL_SPLIT_SEED),
                                "ocfda_k": B1_OCFDA_K, "admissible_units": None}

COMMON = ("protocol", "method", "gselect_arm", "training_seed", "bf16", "geometry", "ocfda_k", "support_sha256",
          "support_provenance.arm", "support_provenance.support_sha256", "support_provenance.support_manifest_sha256",
          "determinism.deterministic_algorithms", "determinism.cuda_matmul_tf32", "determinism.cudnn_tf32",
          "determinism.cublas_workspace_config",
          "validation_split.size", "validation_split.split_seed", "validation_split.indices_sha256",
          "admissible_calibration_units")
SCORED = ("support_provenance.scores_sha256", "support_provenance.scores_verified",
          "support_provenance.custody_verified", "support_provenance.calibration.manifest_sha256",
          "support_provenance.calibration.unit", "support_provenance.calibration.unit_sha256",
          "support_provenance.calibration.source_sha256", "support_provenance.calibration.validation.size",
          "support_provenance.calibration.validation.split_seed",
          "support_provenance.calibration.validation.indices_sha256")
BY_ARM = {"random": ("support_provenance.seed",), "importance": SCORED, "low": SCORED}
NULLABLE = {"admissible_calibration_units"}  # null is a statement: the experiment declared no unit restriction

# The files that can settle a metadata claim without a model: the checkpoint's stored supports, the support and its
# manifest, the scores.pt the manifest names, and the calibration manifest the scores were taken from.
FILES = ("checkpoint_dir", "support_json", "support_manifest", "scores", "calibration_manifest")


def _lookup(metadata: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    node: Any = metadata
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return False, None
        node = node[part]
    return (node is not None or path in NULLABLE), node


def required_fields(arm: Any) -> tuple[str, ...]:
    return COMMON + BY_ARM.get(arm, ())


def provenance_report(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Every required field for the checkpoint's arm, present (with its value) or missing."""

    arm = metadata.get("gselect_arm")
    fields = {}
    for path in required_fields(arm):
        found, value = _lookup(metadata, path)
        fields[path] = {"status": "present", "value": value} if found else {"status": "missing"}
    return {"arm": arm, "arm_known": arm in BY_ARM, "fields": fields}


def missing_required(metadata: Mapping[str, Any]) -> list[str]:
    report = provenance_report(metadata)
    missing = [p for p, f in report["fields"].items() if f["status"] == "missing"]
    return missing if report["arm_known"] else ["gselect_arm"] + missing


def _same(value: Any, file_value: Any) -> bool:
    """A metadata value and a file's value agree (a bool never equals an int of the same truth here)."""

    if isinstance(value, bool) or isinstance(file_value, bool):
        return value is file_value
    return value == file_value


def _checkpoint_supports(checkpoint_dir: str) -> dict[str, dict[str, list[int]]]:
    """The index buffers a checkpoint stores for its Graft, layer -> projection -> indices (no model is constructed)."""

    from safetensors import safe_open

    from ..graft.graft_artifact import _SUPPORT_BUFFER_NAME  # GRAFT's one definition of the stored buffer names

    path = next((os.path.join(checkpoint_dir, name) for name in ("model.safetensors", "graft.safetensors")
                 if os.path.isfile(os.path.join(checkpoint_dir, name))), None)
    if path is None:
        return {}
    supports: dict[str, dict[str, list[int]]] = {}
    with safe_open(path, framework="numpy") as handle:
        for name in handle.keys():
            match = _SUPPORT_BUFFER_NAME.search(name)
            if match:
                layer, projection = match.groups()
                supports.setdefault(layer, {})[projection] = [int(value) for value in handle.get_tensor(name)]
    return supports


def _from_checkpoint(files: Mapping[str, str], metadata: Mapping[str, Any]) -> dict[str, Any]:
    """k and geometry from the supports the checkpoint itself stores (graft_artifact's support buffers)."""

    from ..graft.ocfda import OCFDA_PROJECTIONS

    supports = _checkpoint_supports(files["checkpoint_dir"])
    if not supports:
        return {}
    for layer, projections in supports.items():
        if set(projections) != set(OCFDA_PROJECTIONS):
            raise ValueError(f"layer {layer} stores support buffers for {sorted(projections)}")
    lengths = {len(indices) for projections in supports.values() for indices in projections.values()}
    if len(lengths) != 1:
        raise ValueError(f"the stored support buffers hold differing lengths {sorted(lengths)}")
    aligned = all(len({tuple(sorted(indices)) for indices in projections.values()}) == 1
                  for projections in supports.values())
    return {"ocfda_k": lengths.pop(), "geometry": "aligned" if aligned else "independent"}


def _from_support(files: Mapping[str, str], metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The support file's own hash, k and geometry (read_support verifies the digest the file carries)."""

    from ..graft.support_format import read_support, support_sha256

    payload = read_support(files["support_json"])
    digest = support_sha256(payload)
    return {"support_sha256": digest, "support_provenance.support_sha256": digest,
            "ocfda_k": payload["k"], "geometry": payload["geometry"]}


def _manifest(files: Mapping[str, str]) -> dict[str, Any]:
    with open(files["support_manifest"], encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, Mapping):
        raise ValueError(f"{files['support_manifest']} does not hold a manifest object")
    return dict(manifest)


def _arm_of(manifest: Mapping[str, Any]) -> Any:
    """The arm a support manifest names: its own field for the random arm, its selection for a scoring manifest."""

    from .arms import ARM_SELECTION, RANDOM_MANIFEST_FORMAT

    if manifest.get("format") == RANDOM_MANIFEST_FORMAT:
        return manifest.get("arm")
    scored = manifest.get("metadata")
    selection = dict(scored).get("selection") if isinstance(scored, Mapping) else None
    return {top_or_bottom: arm for arm, top_or_bottom in ARM_SELECTION.items()}.get(selection)


def _from_manifest(files: Mapping[str, str], metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The arm, the support digest and the manifest's own canonical hash, from the manifest file."""

    from .arms import _manifest_sha256

    manifest = _manifest(files)
    arm = _arm_of(manifest)
    return {"gselect_arm": arm, "support_provenance.arm": arm,
            "support_provenance.support_sha256": manifest.get("support_sha256"),
            "support_provenance.support_manifest_sha256": _manifest_sha256(manifest)}


def _from_scores(files: Mapping[str, str], metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The scores file's SHA-256; the scoring manifest must name that same file."""

    from ..foundation.artifacts import sha256_file

    digest = sha256_file(files["scores"])
    if "support_manifest" in files:
        named = _manifest(files).get("scores_sha256")
        if named != digest:
            raise ValueError(f"the scoring manifest names scores {named}, {files['scores']} is {digest}")
    return {"support_provenance.scores_sha256": digest}


def _from_binding(files: Mapping[str, str], metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The manifest binding this support to this arm: the random arm's draw from its seed, and the scored selection."""

    from ..graft.support_format import read_support
    from .arms import support_provenance

    manifest = _manifest(files)
    arm = _arm_of(manifest)
    if arm is None:
        raise ValueError(f"{files['support_manifest']} does not name an arm")
    record = support_provenance(arm, read_support(files["support_json"]), manifest, scores=files.get("scores"))
    values: dict[str, Any] = {"support_provenance.seed": record["seed"]} if "seed" in record else {}
    if "scores_verified" in record:
        values["support_provenance.scores_verified"] = record["scores_verified"]
    return values


def _from_calibration(files: Mapping[str, str], metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The calibration custody fields from the calibration manifest the scores were taken from."""

    from .calibration import manifest_sha256, manifest_split, read_manifest

    manifest = read_manifest(files["calibration_manifest"])
    digest = manifest_sha256(manifest)
    split = manifest_split(manifest)
    values = {"support_provenance.calibration.manifest_sha256": digest,
              "support_provenance.calibration.source_sha256": manifest["source"]["sha256"],
              "support_provenance.calibration.validation.size": split["size"],
              "support_provenance.calibration.validation.split_seed": split["split_seed"],
              "support_provenance.calibration.validation.indices_sha256": split["indices_sha256"]}
    scored = metadata.get("gselect_arm") in ("importance", "low")
    if scored:  # a calibration manifest is the custody of a scored arm's support only
        for key, value in split.items():
            values[f"validation_split.{key}"] = value
    unit = None
    if "support_manifest" in files:
        calibration = dict(_manifest(files).get("metadata") or {}).get("calibration")
        unit = dict(calibration).get("unit") if isinstance(calibration, Mapping) else None
        if isinstance(unit, str):
            values["support_provenance.calibration.unit"] = unit
    elif scored:
        found, unit = _lookup(metadata, "support_provenance.calibration.unit")
        unit = unit if found else None
    units, hashes = manifest["units"], manifest["unit_sha256"]
    unit_sha256 = hashes.get(unit) if isinstance(unit, str) else None
    if unit_sha256 is not None:
        values["support_provenance.calibration.unit_sha256"] = unit_sha256
    claimed = metadata.get("support_provenance")
    claimed = dict(claimed.get("calibration") or {}) if isinstance(claimed, Mapping) else {}
    values["support_provenance.custody_verified"] = bool(
        unit in units and unit != "reserve" and claimed.get("manifest_sha256") == digest
        and claimed.get("unit_sha256") == unit_sha256)  # the conjunction verify_calibration_custody enforces
    return values


# (source, files it needs, required fields it can settle, how). A source whose files contradict each other or the
# record (ValueError, the checks' disagreement signal) settles none of them and its fields are mismatched. Any other
# error is not evidence either way and propagates: an environment that cannot run a check must not read as a verdict.
EVIDENCE = (
    ("checkpoint_dir", ("checkpoint_dir",), ("ocfda_k", "geometry"), _from_checkpoint),
    ("support_json", ("support_json",), ("support_sha256", "ocfda_k", "geometry"), _from_support),
    ("support_manifest", ("support_manifest",),
     ("gselect_arm", "support_provenance.arm", "support_provenance.support_sha256",
      "support_provenance.support_manifest_sha256"),
     _from_manifest),
    ("scores", ("scores",), ("support_provenance.scores_sha256",), _from_scores),
    ("support_json+support_manifest", ("support_json", "support_manifest"),
     ("support_provenance.seed", "support_provenance.scores_verified"), _from_binding),
    ("calibration_manifest", ("calibration_manifest",),
     ("support_provenance.calibration.manifest_sha256", "support_provenance.calibration.unit",
      "support_provenance.calibration.unit_sha256", "support_provenance.calibration.source_sha256",
      "support_provenance.calibration.validation.size", "support_provenance.calibration.validation.split_seed",
      "support_provenance.calibration.validation.indices_sha256", "support_provenance.custody_verified",
      "validation_split.size", "validation_split.split_seed", "validation_split.indices_sha256"),
     _from_calibration),
)


def _file_evidence(files: Mapping[str, str], metadata: Mapping[str, Any]) -> tuple[dict, dict]:
    """Fields an independent file check established (value, source) and fields whose check ran and disagreed."""

    checked: dict[str, tuple[Any, str]] = {}
    failed: dict[str, str] = {}
    for source, needs, covers, derive in EVIDENCE:
        if not all(name in files for name in needs):
            continue
        try:
            values = derive(files, metadata)
        except ValueError as error:  # the files disagree: the claim is contradicted, not merely unverified
            reason = f"{source} ({type(error).__name__}: {error})"
            for field in covers:
                checked.pop(field, None)
                failed[field] = reason
            continue
        for field, value in values.items():
            checked[field] = (value, source)
    return checked, failed


def qualify(metadata: Mapping[str, Any], contract: Mapping[str, Any] = GSELECT_CONTRACT, *,
            files: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Verdict of ``metadata`` under ``contract``: qualified / not_qualified / insufficient_evidence.

    ``files`` names the files available for independent checks (a subset of ``FILES``); without it every present field
    is only declared. The report's ``evidence`` says, per required field, ``verified`` (a check against a file ran and
    agreed), ``declared`` (metadata only, or a check that disagreed — also a ``mismatched`` entry) or ``missing``. A
    field of the contract's ``require_verified`` that is not ``verified`` is listed under ``unverified`` and can never
    be ``qualified``.
    """

    report = provenance_report(metadata)
    missing = missing_required(metadata)
    named = {name: str(value) for name, value in (files or {}).items() if value is not None}
    unknown = sorted(set(named) - set(FILES))
    if unknown:
        raise ValueError(f"unknown files entries {unknown}; expected a subset of {list(FILES)}")
    for name, path in named.items():
        if not (os.path.isdir(path) if name == "checkpoint_dir" else os.path.isfile(path)):
            raise FileNotFoundError(f"{name}: {path}")
    checked, failed = _file_evidence(named, metadata)

    get = lambda path: _lookup(metadata, path)  # noqa: E731
    mismatched, not_declared = [], []

    def expect(path, ok, want):
        found, value = get(path)
        if found and not ok(value):
            mismatched.append({"field": path, "value": value, "contract": want})

    expect("protocol", lambda v: v == contract["protocol"], contract["protocol"])
    expect("ocfda_k", lambda v: v == contract["ocfda_k"], contract["ocfda_k"])
    expect("bf16", lambda v: v is True, True)
    expect("geometry", lambda v: v == "aligned", "aligned")
    expect("determinism.deterministic_algorithms", lambda v: v is True, True)
    expect("determinism.cuda_matmul_tf32", lambda v: v is False, False)
    expect("determinism.cudnn_tf32", lambda v: v is False, False)
    size, seed = contract["validation_split"]
    expect("validation_split.size", lambda v: v == size, size)
    expect("validation_split.split_seed", lambda v: v == seed, seed)
    if metadata.get("gselect_arm") in ("importance", "low"):
        expect("support_provenance.scores_verified", lambda v: v is True, True)
        expect("support_provenance.custody_verified", lambda v: v is True, True)
        found_c, custody = get("support_provenance.calibration.validation")
        found_t, trained = get("validation_split")
        if found_c and found_t and dict(custody) != dict(trained):
            mismatched.append({"field": "validation_split", "value": trained,
                               "contract": "the calibration custody's split", "custody": custody})
        units = contract.get("admissible_units")
        if units is None:
            not_declared.append("admissible_units")
        else:
            expect("support_provenance.calibration.unit", lambda v: v in units, list(units))

    evidence = {}
    for path in required_fields(metadata.get("gselect_arm")):
        found, value = get(path)
        if not found:
            evidence[path] = "missing"
        elif path in failed:
            evidence[path] = "declared"  # a check ran and did not agree: the claim stays a claim
            mismatched.append({"field": path, "value": value, "source": failed[path]})
        elif path in checked:
            file_value, source = checked[path]
            if _same(value, file_value):
                evidence[path] = "verified"
            else:
                evidence[path] = "declared"
                mismatched.append({"field": path, "value": value, "file": file_value, "source": source})
        else:
            evidence[path] = "declared"

    unverified = [path for path in (contract.get("require_verified") or ()) if evidence.get(path) != "verified"]
    if mismatched:
        verdict = "not_qualified"
    elif missing or not_declared or unverified:
        verdict = "insufficient_evidence"
    else:
        verdict = "qualified"
    return {"verdict": verdict, "missing": missing, "mismatched": mismatched, "not_declared": not_declared,
            "unverified": unverified, "evidence": evidence, "files": named,
            "contract": {k: list(v) if isinstance(v, tuple) else v for k, v in contract.items()}, "report": report}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Provenance report and qualification of a G-SELECT checkpoint's metadata.")
    parser.add_argument("checkpoint_dir")
    parser.add_argument("--split", nargs=2, type=int, metavar=("SIZE", "SEED"),
                        default=list(GSELECT_CONTRACT["validation_split"]))
    parser.add_argument("--unit", action="append", default=None, help="admissible calibration unit (repeatable)")
    parser.add_argument("--k", type=int, default=GSELECT_CONTRACT["ocfda_k"])
    parser.add_argument("--support-json", default=None, help="support.json to check the metadata's support hash against")
    parser.add_argument("--support-manifest", default=None, help="the support manifest (select_support / arms output)")
    parser.add_argument("--scores", default=None, help="the scores.pt the scoring manifest names")
    parser.add_argument("--calibration-manifest", default=None, help="the calibration manifest the scores came from")
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="do not re-check the checkpoint's own stored support buffers")
    args = parser.parse_args(argv)
    with open(os.path.join(args.checkpoint_dir, METADATA_NAME), encoding="utf-8") as fh:
        metadata = json.load(fh)
    contract = dict(GSELECT_CONTRACT, validation_split=tuple(args.split), ocfda_k=args.k, admissible_units=args.unit)
    files = {} if args.no_checkpoint else {"checkpoint_dir": args.checkpoint_dir}
    for name, value in (("support_json", args.support_json), ("support_manifest", args.support_manifest),
                        ("scores", args.scores), ("calibration_manifest", args.calibration_manifest)):
        if value:
            files[name] = value
    print(json.dumps(qualify(metadata, contract, files=files), indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
