"""G-SELECT Connections that used to hold only because two modules repeated the same literal (G5a)."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from fine_tuning.protocol import b1_constants
from fine_tuning.selection import arm_checkpoint_admission, arms, calibration
from fine_tuning.selection import train_arm
from fine_tuning.train import checkpoints


class ArmVocabulary(unittest.TestCase):
    def test_checkpoint_admission_uses_the_selection_arms(self):
        self.assertIs(arm_checkpoint_admission.H01_ARMS, arms.ARMS)


class ValidationSplit(unittest.TestCase):
    """The calibration pool must exclude exactly the validation split an H01 training run holds out."""

    def test_calibration_excludes_the_split_the_training_cli_uses_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            arms.write_random_support(Path(tmp) / "r", 7001, num_layers=2, hidden_size=8, intermediate_size=16, k=2)
            argv = ["train_arm", "--model", "m", "--train-data", "d.json", "--artifact-manifest", "a.json",
                    "--support-json", str(Path(tmp) / "r" / "support.json"),
                    "--support-manifest", str(Path(tmp) / "r" / "manifest.json"),
                    "--arm", "random", "--output-dir", tmp, "--seed", "1"]
            seen = {}
            with mock.patch.object(train_arm, "train", lambda **k: seen.update(k)), mock.patch.object(sys, "argv", argv):
                train_arm.main()
        self.assertEqual((seen["val_set_size"], seen["val_split_seed"]),
                         (calibration.VAL_SET_SIZE, calibration.VAL_SPLIT_SEED))
        self.assertEqual((calibration.VAL_SET_SIZE, calibration.VAL_SPLIT_SEED),
                         (b1_constants.H01_VAL_SET_SIZE, b1_constants.H01_VAL_SPLIT_SEED))


class CheckpointProvenance(unittest.TestCase):
    """TRAIN writes the H01 metadata PROTOCOL qualifies; both name the same metadata file."""

    def test_protocol_reads_the_file_train_writes(self):
        from fine_tuning.selection import qualification

        self.assertEqual(qualification.METADATA_NAME, checkpoints.METADATA_NAME)

    def test_train_guards_writing_with_protocols_required_fields(self):
        from fine_tuning.selection import qualification
        from fine_tuning.train import finetune

        self.assertIs(finetune.h01_missing_required, qualification.missing_required)


if __name__ == "__main__":
    unittest.main()
