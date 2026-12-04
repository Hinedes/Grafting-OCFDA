"""PROTOCOL: H01 checkpoint provenance and qualification, separate from reading (owner D2, 2026-12-04)."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from fine_tuning.protocol import h01_admission as A
from fine_tuning.selection.h01_calibration import split_identity
from fine_tuning.train import checkpoints, finetune

SPLIT = split_identity(range(120), 120, 42)
DETERMINISM = {"deterministic_algorithms": True, "warn_only": False, "cuda_matmul_tf32": False, "cudnn_tf32": False,
               "cublas_workspace_config": ":4096:8"}


def base(arm):
    """What every OCFDA run's metadata carries (finetune.train), for an H01 run of ``arm``."""
    return {"protocol": "H01-GSELECT", "method": f"h01-{arm}", "training_seed": 1, "bf16": True, "geometry": "aligned",
            "ocfda_k": 57, "support_sha256": "a" * 64, "target_modules": ["gate_proj", "up_proj", "down_proj"],
            "support_source": "explicit", "support_seed": None, "l_intended": True, "optimizer_name": "adamw",
            "weight_decay": 0.0}


def new_checkpoint(arm="importance", unit="subset_0", split=SPLIT, custody_split=SPLIT, declared=None):
    """Metadata as train() now writes it: base fields plus finetune._h01_metadata."""
    if arm == "random":
        record = {"arm": "random", "support_sha256": "a" * 64, "support_manifest_sha256": "b" * 64, "seed": 7001,
                  "support_manifest_format": "h01-random-support-manifest-v1"}
    else:
        record = {"arm": arm, "support_sha256": "a" * 64, "support_manifest_sha256": "b" * 64,
                  "support_manifest_format": "h01-score-manifest-v1", "scores_sha256": "c" * 64,
                  "scores_verified": True, "custody_verified": True,
                  "calibration": {"manifest_sha256": "m" * 64, "unit": unit, "unit_sha256": "u" * 64,
                                  "source_sha256": "s" * 64, "validation": custody_split}}
    return dict(base(arm), **finetune._h01_metadata(arm, record, DETERMINISM, split, declared))


def historical():
    """The shape _validate_h01_metadata admits today (tests/test_h01_legacy): no split, seed, custody or TF32 record."""
    return dict(base("importance"), gselect_arm="importance", determinism={"deterministic_algorithms": True},
                support_provenance={"arm": "importance", "support_sha256": "a" * 64})


class Separation(unittest.TestCase):
    def test_historical_metadata_stays_readable_and_is_not_qualified_by_assumption(self):
        old = historical()
        checkpoints._validate_h01_metadata(old)  # reading: unchanged, still admitted
        verdict = A.qualify(old)
        self.assertEqual(verdict["verdict"], "insufficient_evidence")
        self.assertEqual(verdict["mismatched"], [])
        for field in ("validation_split.size", "determinism.cuda_matmul_tf32", "support_provenance.calibration.unit",
                      "support_provenance.custody_verified", "admissible_calibration_units"):
            self.assertIn(field, verdict["missing"])
            self.assertEqual(verdict["report"]["fields"][field], {"status": "missing"})

    def test_new_checkpoints_carry_every_required_field(self):
        for arm in ("random", "importance", "low"):
            with self.subTest(arm=arm):
                self.assertEqual(A.missing_required(new_checkpoint(arm)), [])
        self.assertIn("support_provenance.seed", A.required_fields("random"))
        self.assertIn("support_provenance.calibration.validation.indices_sha256", A.required_fields("low"))
        self.assertEqual(A.missing_required({"gselect_arm": "other"})[0], "gselect_arm")
        nulls = new_checkpoint("random")
        nulls["support_provenance"]["seed"] = None  # a null is no evidence, except where null is itself a statement
        nulls["validation_split"] = None
        self.assertEqual(A.missing_required(nulls), ["validation_split.size", "validation_split.split_seed",
                                                     "validation_split.indices_sha256", "support_provenance.seed"])

    def test_undeclared_units_are_a_recorded_statement_not_a_missing_field(self):
        meta = new_checkpoint(declared=None)
        self.assertEqual(meta["admissible_calibration_units"], None)
        self.assertEqual(A.provenance_report(meta)["fields"]["admissible_calibration_units"]["status"], "present")
        del meta["admissible_calibration_units"]
        self.assertIn("admissible_calibration_units", A.missing_required(meta))


class Qualification(unittest.TestCase):
    def test_random_arm_qualifies_under_the_h01_contract(self):
        self.assertEqual(A.qualify(new_checkpoint("random"))["verdict"], "qualified")

    def test_scored_arms_need_the_contract_to_declare_admissible_units(self):
        meta = new_checkpoint(unit="pool")
        verdict = A.qualify(meta)
        self.assertEqual((verdict["verdict"], verdict["not_declared"]), ("insufficient_evidence", ["admissible_units"]))
        self.assertEqual(A.qualify(meta, dict(A.H01_CONTRACT, admissible_units=["pool"]))["verdict"], "qualified")
        self.assertEqual(A.qualify(meta, dict(A.H01_CONTRACT, admissible_units=["subset_0"]))["verdict"],
                         "not_qualified")
        sub = new_checkpoint(unit="subset_3")
        self.assertEqual(A.qualify(sub, dict(A.H01_CONTRACT, admissible_units=["subset_3"]))["verdict"], "qualified")

    def test_the_split_is_judged_against_the_declared_contract_and_against_custody(self):
        other = split_identity(range(200), 200, 7)
        meta = new_checkpoint("random", split=other)
        self.assertEqual(A.qualify(meta)["verdict"], "not_qualified")  # H01 declares 120/42
        self.assertEqual(A.qualify(meta, dict(A.H01_CONTRACT, validation_split=(200, 7)))["verdict"], "qualified")
        broken = new_checkpoint(split=SPLIT, custody_split=other)
        units = dict(A.H01_CONTRACT, admissible_units=["subset_0"])
        fields = [m["field"] for m in A.qualify(broken, units)["mismatched"]]
        self.assertEqual(fields, ["validation_split"])

    def test_execution_settings_and_k_are_contract_criteria(self):
        units = dict(A.H01_CONTRACT, admissible_units=["subset_0"])
        for field, value in (("bf16", False), ("geometry", "spread"), ("ocfda_k", 16)):
            with self.subTest(field=field):
                self.assertEqual(A.qualify(dict(new_checkpoint(), **{field: value}), units)["verdict"],
                                 "not_qualified")
        tf32 = new_checkpoint()
        tf32["determinism"] = dict(DETERMINISM, cuda_matmul_tf32=True)
        self.assertEqual(A.qualify(tf32, units)["verdict"], "not_qualified")
        k16 = dict(new_checkpoint(), ocfda_k=16)
        self.assertEqual(A.qualify(k16, dict(units, ocfda_k=16))["verdict"], "qualified")  # another contract's k

    def test_cli_reads_metadata_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, A.METADATA_NAME).write_text(json.dumps(historical()))
            out = io.StringIO()
            with redirect_stdout(out):
                A.main([tmp, "--unit", "subset_0"])
        self.assertEqual(json.loads(out.getvalue())["verdict"], "insufficient_evidence")


if __name__ == "__main__":
    unittest.main()
