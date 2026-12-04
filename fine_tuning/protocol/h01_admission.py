"""H01-GSELECT checkpoints: provenance and scientific qualification, kept apart from reading.

Three responsibilities (owner D2, 2026-12-04):
  reading        ``fine_tuning.train.checkpoints.load_checkpoint``. Unchanged here; its existing H01 admission
                 (``_validate_h01_metadata``) is not widened, so no historical checkpoint is newly refused.
  provenance     ``provenance_report``: which provenance a checkpoint's metadata actually carries. A field that is not
                 there is reported as missing; it is never filled in or assumed.
  qualification  ``qualify``: whether that evidence satisfies one declared scientific contract. Missing evidence or a
                 criterion the contract does not declare gives ``insufficient_evidence``, never ``qualified``.
New checkpoints: ``train()`` refuses to write H01 metadata that lacks a field of ``required_fields`` (missing_required).

  python -m fine_tuning.protocol.h01_admission CHECKPOINT_DIR [--split SIZE SEED] [--unit U ...] [--k K]
reads the metadata file only (no model, no tokenizer) and prints the report and the verdict.
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Mapping, Sequence

from .b1_constants import B1_OCFDA_K, H01_PROTOCOL, H01_VAL_SET_SIZE, H01_VAL_SPLIT_SEED

METADATA_NAME = "supertuning_config.json"  # fine_tuning.train.checkpoints.METADATA_NAME

# The contract the frozen H01 admission encodes today. k=57 is that historical protocol's value (it is B1's k); another
# contract declares its own. Admissible calibration units are not declared by this contract: an experiment declares
# them (owner D1), so a contract without them cannot qualify a scored checkpoint.
H01_CONTRACT: dict[str, Any] = {"protocol": H01_PROTOCOL, "validation_split": (H01_VAL_SET_SIZE, H01_VAL_SPLIT_SEED),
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


def qualify(metadata: Mapping[str, Any], contract: Mapping[str, Any] = H01_CONTRACT) -> dict[str, Any]:
    """Verdict of ``metadata`` under ``contract``: qualified / not_qualified / insufficient_evidence."""

    report = provenance_report(metadata)
    missing = missing_required(metadata)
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
    if mismatched:
        verdict = "not_qualified"
    elif missing or not_declared:
        verdict = "insufficient_evidence"
    else:
        verdict = "qualified"
    return {"verdict": verdict, "missing": missing, "mismatched": mismatched, "not_declared": not_declared,
            "contract": {k: list(v) if isinstance(v, tuple) else v for k, v in contract.items()}, "report": report}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Provenance report and qualification of an H01 checkpoint's metadata.")
    parser.add_argument("checkpoint_dir")
    parser.add_argument("--split", nargs=2, type=int, metavar=("SIZE", "SEED"),
                        default=list(H01_CONTRACT["validation_split"]))
    parser.add_argument("--unit", action="append", default=None, help="admissible calibration unit (repeatable)")
    parser.add_argument("--k", type=int, default=H01_CONTRACT["ocfda_k"])
    args = parser.parse_args(argv)
    with open(os.path.join(args.checkpoint_dir, METADATA_NAME), encoding="utf-8") as fh:
        metadata = json.load(fh)
    contract = dict(H01_CONTRACT, validation_split=tuple(args.split), ocfda_k=args.k, admissible_units=args.unit)
    print(json.dumps(qualify(metadata, contract), indent=2, sort_keys=True, default=str))


if __name__ == "__main__":
    main()
