"""CPU tests: B1/G-SELECT training requirements belong to the declared protocol's contract, not to train()."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import fine_tuning.train.finetune as finetune  # noqa: E402
from fine_tuning.protocol.training_contracts import check_manifest_pin, check_ocfda_request  # noqa: E402

MANIFEST_REQUIRED = "B1 OCFDA requires an artifact manifest"
ADAMW_AND_WEIGHT_DECAY = "B1 OCFDA fixes AdamW with zero weight decay"
K_IS_57 = "B1 OCFDA fixes k=57"
NOT_A_B1_MANIFEST = "B1 OCFDA requires a B1 artifact manifest"
MODEL_PIN = "B1 OCFDA training arguments do not match the artifact manifest model pin"

B1 = dict(adapter_name="ocfda", optimizer_name="adamw", weight_decay=0.0, ocfda_k=57, protocol="B1-OCFDA")
B1_MANIFEST = {"protocol": "B1-OCFDA", "model": "m", "model_revision": "r", "tokenizer_revision": "r"}


class _Load(Exception):
    """Sentinel raised by the patched loaders: reaching them means the request was accepted."""


def _fail(*args, **kwargs):
    raise _Load()


class TrainingContractTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.manifest = self.write_manifest("b1.json", B1_MANIFEST)

    def write_manifest(self, name, record):
        path = self.dir / name
        path.write_text(json.dumps(record))
        return str(path)

    def train_reaches_load(self, **kwargs):
        """Call train(); return "reached_load" when the model load is what fails first."""
        kwargs.setdefault("base_model", "unused")
        with mock.patch.object(finetune.AutoModelForCausalLM, "from_pretrained", side_effect=_fail), \
                mock.patch.object(finetune.AutoTokenizer, "from_pretrained", side_effect=_fail), \
                mock.patch.object(finetune, "load_dataset", side_effect=_fail):
            try:
                finetune.train(**kwargs)
            except _Load:
                return "reached_load"
        return "finished"

    def test_declared_b1_protocol_holds_ocfda_to_the_b1_request(self):
        cases = [(MANIFEST_REQUIRED, {}),
                 (ADAMW_AND_WEIGHT_DECAY, dict(artifact_manifest_path=self.manifest, optimizer_name="adam")),
                 (ADAMW_AND_WEIGHT_DECAY, dict(artifact_manifest_path=self.manifest, weight_decay=0.01)),
                 (K_IS_57, dict(artifact_manifest_path=self.manifest, ocfda_k=16))]
        for message, override in cases:
            with self.subTest(message=message, override=override), self.assertRaises(ValueError) as caught:
                self.train_reaches_load(**dict(B1, **override))
            self.assertEqual(str(caught.exception), message)

    def test_declared_b1_protocol_holds_the_manifest_to_the_b1_pin(self):
        other_model = self.write_manifest("other.json", dict(B1_MANIFEST, model="other"))
        foreign = self.write_manifest("foreign.json", dict(B1_MANIFEST, protocol="X"))
        cases = [(MODEL_PIN, other_model), (NOT_A_B1_MANIFEST, foreign)]
        for message, path in cases:
            with self.subTest(message=message), self.assertRaises(ValueError) as caught:
                self.train_reaches_load(**dict(B1, artifact_manifest_path=path, base_model="m",
                                               model_revision="r"))
            self.assertEqual(str(caught.exception), message)

    def test_no_declared_protocol_is_not_held_to_b1(self):
        self.assertEqual(
            self.train_reaches_load(adapter_name="ocfda", protocol=None, ocfda_k=16, optimizer_name="adam"),
            "reached_load",
        )

    def test_an_omitted_protocol_is_no_protocol(self):
        self.assertEqual(self.train_reaches_load(adapter_name="ocfda", ocfda_k=16, optimizer_name="adam"),
                         "reached_load")


class DirectContractCallTests(unittest.TestCase):
    def test_request_rules_are_a_noop_without_a_declared_protocol(self):
        check_ocfda_request(None, artifact_manifest_path="", optimizer_name="adam", weight_decay=0.01,
                            ocfda_k=16)

    def test_pin_is_a_noop_without_a_declared_protocol(self):
        check_manifest_pin(None, None, base_model="m", model_revision="r", tokenizer_revision="")

    def test_gselect_is_held_to_the_request_rules(self):
        with self.assertRaises(ValueError) as caught:
            check_ocfda_request("H01-GSELECT", artifact_manifest_path="", optimizer_name="adamw",
                                weight_decay=0.0, ocfda_k=57)
        self.assertEqual(str(caught.exception), MANIFEST_REQUIRED)
        with self.assertRaises(ValueError) as caught:
            check_ocfda_request("H01-GSELECT", artifact_manifest_path="manifest.json", optimizer_name="adam",
                                weight_decay=0.0, ocfda_k=57)
        self.assertEqual(str(caught.exception), ADAMW_AND_WEIGHT_DECAY)
        with self.assertRaises(ValueError) as caught:
            check_ocfda_request("H01-GSELECT", artifact_manifest_path="manifest.json", optimizer_name="adamw",
                                weight_decay=0.01, ocfda_k=57)
        self.assertEqual(str(caught.exception), ADAMW_AND_WEIGHT_DECAY)
        with self.assertRaises(ValueError) as caught:
            check_ocfda_request("H01-GSELECT", artifact_manifest_path="manifest.json", optimizer_name="adamw",
                                weight_decay=0.0, ocfda_k=16)
        self.assertEqual(str(caught.exception), K_IS_57)
        check_ocfda_request("H01-GSELECT", artifact_manifest_path="manifest.json", optimizer_name="adamw",
                            weight_decay=0.0, ocfda_k=57)

    def test_gselect_is_held_to_the_pin(self):
        with self.assertRaises(ValueError) as caught:
            check_manifest_pin("H01-GSELECT", None, base_model="m", model_revision="r", tokenizer_revision="r")
        self.assertEqual(str(caught.exception), NOT_A_B1_MANIFEST)
        with self.assertRaises(ValueError) as caught:
            check_manifest_pin("H01-GSELECT", {"protocol": "X"}, base_model="m", model_revision="r",
                               tokenizer_revision="r")
        self.assertEqual(str(caught.exception), NOT_A_B1_MANIFEST)
        with self.assertRaises(ValueError) as caught:
            check_manifest_pin("H01-GSELECT", dict(B1_MANIFEST, model="other"), base_model="m",
                               model_revision="r", tokenizer_revision="r")
        self.assertEqual(str(caught.exception), MODEL_PIN)
        with self.assertRaises(ValueError) as caught:
            check_manifest_pin("H01-GSELECT", dict(B1_MANIFEST, model_revision="other"), base_model="m",
                               model_revision="r", tokenizer_revision="r")
        self.assertEqual(str(caught.exception), MODEL_PIN)
        # the matching pin passes, and an empty tokenizer revision falls back to the model revision
        check_manifest_pin("H01-GSELECT", dict(B1_MANIFEST), base_model="m", model_revision="r",
                           tokenizer_revision="r")
        check_manifest_pin("H01-GSELECT", dict(B1_MANIFEST), base_model="m", model_revision="r",
                           tokenizer_revision="")


if __name__ == "__main__":
    unittest.main()
