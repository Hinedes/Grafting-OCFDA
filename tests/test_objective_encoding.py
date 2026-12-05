"""CPU-only check: G-SELECT calibration encoding matches the real finetune.train() pipeline.

train() runs for real on a tiny random Llama, saved to a temp dir (no pretrained
weights), with the Llama-3.2-1B tokenizer from the local HF cache. Only Trainer is
replaced by a recorder that raises once it has the datasets and the collator.
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from transformers import AutoTokenizer, DataCollatorForSeq2Seq, LlamaConfig, LlamaForCausalLM

import fine_tuning.train.finetune as finetune
import fine_tuning.gperf.training as gperf_training  # G-PERF selects the Trainer for the eager head
from fine_tuning.selection.objective import (
    LIntendedCollator,
    count_labels,
    count_shifted,
    encode_calibration_examples,
    generate_prompt,
)
from fine_tuning.graft.support_format import canonical_support, support_sha256
from fine_tuning.graft.ocfda import OCFDA_PROJECTIONS
from fine_tuning.foundation.artifacts import sha256_file
from fine_tuning.selection.calibration import split_identity

# 32 is too small: the instruction template alone is about 30-45 tokens.
CUTOFF = 96
KEYS = ("input_ids", "attention_mask", "labels")
LONG_INSTRUCTION = " ".join(["Describe in careful detail the scenery you can see"] * 12)


def _find_snapshot():
    hub = Path(os.environ.get("HF_HUB_CACHE") or Path.home() / ".cache/huggingface/hub")
    found = sorted((hub / "models--meta-llama--Llama-3.2-1B" / "snapshots").glob("*/tokenizer.json"))
    return found[0].parent if found else None


SNAPSHOT = _find_snapshot()


class _Captured(Exception):
    """Raised by the recording Trainer once train() has built its datasets and collator."""


def _point(instruction, inp, output):
    return {"instruction": instruction, "input": inp, "output": output}


def _key(point):
    return (point["instruction"], point["input"], point["output"])


def _exact_cutoff_point(tokenizer):
    """First output prefix whose prompt is exactly CUTOFF-1 tokens, not ending in EOS."""
    base = "alpha beta gamma delta epsilon zeta eta theta iota kappa " * 40
    for n in range(1, len(base) + 1):
        point = _point("Continue the text.", "", base[:n])
        ids = tokenizer(finetune.generate_prompt(point))["input_ids"]
        if len(ids) == CUTOFF - 1 and ids[-1] != tokenizer.eos_token_id:
            return point
    raise AssertionError("no text prefix gives cutoff_len-1 prompt tokens")


def _data_points(tokenizer):
    short = _point("Add the numbers.", "2 and 3", "5")
    long_prompt = _point(LONG_INSTRUCTION, "", "a long answer")
    exact = _exact_cutoff_point(tokenizer)
    others = [
        _point("Translate to French.", "hello world", "bonjour monde"),
        _point("Name a colour.", "", "blue"),
    ]
    return [short, long_prompt, exact, *others]


def _set_gselect_score_pad(tokenizer):
    # Mirrors fine_tuning/selection/select_support.py, which the scorer uses before collating.
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"


@unittest.skipUnless(SNAPSHOT is not None, "Llama-3.2-1B tokenizer not in local HF cache")
class TrainPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        cls.tokenizer = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
        cls.model_dir = root / "tiny-llama"
        torch.manual_seed(0)
        config = LlamaConfig(
            vocab_size=len(cls.tokenizer),
            hidden_size=16,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=256,
        )
        LlamaForCausalLM(config).save_pretrained(cls.model_dir)
        cls.tokenizer.save_pretrained(cls.model_dir)
        cls.data = _data_points(cls.tokenizer)
        cls.data_path = root / "train.json"
        cls.data_path.write_text("".join(json.dumps(p) + "\n" for p in cls.data))
        cls.cases = cls.data[:3]  # short, over-cutoff, exactly cutoff-1
        cls.plain = cls._run_train()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def _run_train(cls, **overrides):
        captured = {}

        class FakeTrainer:
            def __init__(self, **kwargs):
                captured.update(kwargs)
                raise _Captured()

        kwargs = dict(
            base_model=str(cls.model_dir),
            data_path=str(cls.data_path),
            output_dir=str(Path(cls.tmp.name) / "out"),
            adapter_name="no",
            val_set_size=0,
            cutoff_len=CUTOFF,
            batch_size=1,
            micro_batch_size=1,
            num_epochs=1,
            seed=0,
        )
        kwargs.update(overrides)
        with mock.patch.object(gperf_training, "Trainer", FakeTrainer):
            try:
                finetune.train(**kwargs)
            except _Captured:
                return captured
        raise AssertionError("train() returned without reaching Trainer")

    def _by_content(self, dataset):
        return {(r["instruction"], r["input"], r["output"]): r for r in dataset}

    def _case_features(self, dataset):
        rows = self._by_content(dataset)
        return [{k: list(rows[_key(p)][k]) for k in KEYS} for p in self.cases]

    def _calibration_collator(self):
        _set_gselect_score_pad(self.tokenizer)
        return LIntendedCollator(
            DataCollatorForSeq2Seq(self.tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True)
        )

    def _check_matches_calibration(self, dataset):
        self.assertEqual(len(dataset), len(self.data))
        rows = self._by_content(dataset)
        for point in self.data:
            row = rows[_key(point)]
            expected = encode_calibration_examples(self.tokenizer, [point], max_length=CUTOFF)[0]
            for key in KEYS:
                self.assertEqual(list(row[key]), expected[key], f"{key} differs for {point['output']!r}")

    def _check_masking_collator(self, captured):
        collator = captured["data_collator"]
        self.assertIsInstance(collator, LIntendedCollator)
        self._check_matches_calibration(captured["train_dataset"])
        got = collator(self._case_features(captured["train_dataset"]))
        want = self._calibration_collator()(
            encode_calibration_examples(self.tokenizer, self.cases, max_length=CUTOFF)
        )
        for key in KEYS:
            self.assertTrue(torch.equal(got[key], want[key]), f"{key} differs from calibration collator")

    def test_training_examples_match_calibration_encoding(self):
        self.assertIsNone(self.plain["eval_dataset"])
        self._check_matches_calibration(self.plain["train_dataset"])

    def test_boundary_cases(self):
        eos = self.tokenizer.eos_token_id
        rows = self._by_content(self.plain["train_dataset"])
        short, long_prompt, exact = self.cases

        ids = list(rows[_key(short)]["input_ids"])
        self.assertLess(len(ids), CUTOFF)
        self.assertEqual(ids[-1], eos)

        ids = list(rows[_key(long_prompt)]["input_ids"])
        self.assertGreater(len(self.tokenizer(finetune.generate_prompt(long_prompt))["input_ids"]), CUTOFF)
        self.assertEqual(len(ids), CUTOFF)
        self.assertNotEqual(ids[-1], eos)

        ids = list(rows[_key(exact)]["input_ids"])
        self.assertEqual(len(self.tokenizer(finetune.generate_prompt(exact))["input_ids"]), CUTOFF - 1)
        self.assertEqual(len(ids), CUTOFF)
        self.assertEqual(ids[-1], eos)

    def test_prompt_template_matches_finetune(self):
        for point in self.data:
            self.assertEqual(finetune.generate_prompt(point), generate_prompt(point))

    def test_training_collator_does_not_mask_labels(self):
        collator = self.plain["data_collator"]
        self.assertIsInstance(collator, DataCollatorForSeq2Seq)
        self.assertEqual(collator.tokenizer.pad_token_id, 0)
        self.assertEqual(collator.tokenizer.padding_side, "left")
        batch = collator(self._case_features(self.plain["train_dataset"]))
        expected = torch.where(
            batch["attention_mask"] == 1, batch["input_ids"], torch.full_like(batch["input_ids"], -100)
        )
        self.assertTrue(torch.equal(batch["labels"], expected))

    def test_calibration_collator_masks_only_first_real_label(self):
        train_batch = self.plain["data_collator"](self._case_features(self.plain["train_dataset"]))
        cal_batch = self._calibration_collator()(
            encode_calibration_examples(self.tokenizer, self.cases, max_length=CUTOFF)
        )
        self.assertTrue(torch.equal(cal_batch["input_ids"], train_batch["input_ids"]))
        self.assertTrue(torch.equal(cal_batch["attention_mask"], train_batch["attention_mask"]))

        expected = train_batch["labels"].clone()
        first = (train_batch["attention_mask"] != 0).long().argmax(dim=1)
        expected[torch.arange(expected.shape[0]), first] = -100
        self.assertTrue(torch.equal(cal_batch["labels"], expected))
        self.assertEqual(count_labels(cal_batch["labels"]), count_shifted(cal_batch["labels"]))

    def test_l_intended_train_run_gselect_ocfda_path(self):
        payload = canonical_support(
            {str(layer): {p: list(range(57)) for p in OCFDA_PROJECTIONS} for layer in range(2)},
            num_layers=2,
            hidden_size=16,
            intermediate_size=64,
            k=57,
            geometry="aligned",
        )
        supports = payload["supports"]
        manifest = Path(self.tmp.name) / "manifest.json"
        manifest.write_text(json.dumps({
            "protocol": "B1-OCFDA",
            "model": str(self.model_dir),
            "model_revision": "",
            "tokenizer_revision": "",
        }))
        captured = self._run_train(
            adapter_name="ocfda",
            l_intended=True,
            supports=supports,
            ocfda_k=57,
            ocfda_geometry="aligned",
            support_seed=None,
            artifact_manifest_path=str(manifest),
            optimizer_name="adamw",
            protocol="H01-GSELECT",
            method_name="h01-importance",
            gselect_arm="importance",
            support_provenance={"arm": "importance", "support_sha256": support_sha256(payload),
                                "support_manifest_format": "h01-score-manifest-v1", "scores_verified": True,
                                "custody_verified": True,
                                # this run declares val_set_size=0; its custody must record that same split and file
                                "calibration": {"manifest_sha256": "m", "unit": "subset_0", "unit_sha256": "u",
                                                "validation": split_identity([], 0, 42),
                                                "source_sha256": sha256_file(str(self.data_path))}},
            bf16=True,
        )
        self._check_masking_collator(captured)

    def _gselect_save(self, output_dir):
        """train() through the real save path with a Trainer that takes zero steps (no optimisation, CPU)."""

        class NoStepTrainer:
            def __init__(self, **kwargs):
                self.state = mock.Mock(global_step=0)

            def add_callback(self, callback):
                pass

            def train(self, resume_from_checkpoint=None):
                pass

        payload = canonical_support(
            {str(layer): {p: list(range(57)) for p in OCFDA_PROJECTIONS} for layer in range(2)},
            num_layers=2, hidden_size=16, intermediate_size=64, k=57, geometry="aligned")
        manifest = Path(self.tmp.name) / "manifest_save.json"
        manifest.write_text(json.dumps({"protocol": "B1-OCFDA", "model": str(self.model_dir), "model_revision": "",
                                        "tokenizer_revision": ""}))
        record = {"arm": "importance", "support_sha256": support_sha256(payload), "support_manifest_sha256": "b" * 64,
                  "support_manifest_format": "h01-score-manifest-v1", "scores_sha256": "c" * 64,
                  "scores_verified": True, "custody_verified": True,
                  "calibration": {"manifest_sha256": "m", "unit": "pool", "unit_sha256": "u",
                                  "validation": split_identity([], 0, 42),
                                  "source_sha256": sha256_file(str(self.data_path))}}
        with mock.patch.object(gperf_training, "Trainer", NoStepTrainer), \
                mock.patch.object(finetune, "_gselect_determinism", lambda: {
                    "deterministic_algorithms": True, "warn_only": False, "cuda_matmul_tf32": False,
                    "cudnn_tf32": False, "cublas_workspace_config": ":4096:8"}):
            finetune.train(base_model=str(self.model_dir), data_path=str(self.data_path), output_dir=str(output_dir),
                           adapter_name="ocfda", val_set_size=0, cutoff_len=CUTOFF, batch_size=1, micro_batch_size=1,
                           num_epochs=1, seed=0, l_intended=True, supports=payload["supports"], ocfda_k=57,
                           ocfda_geometry="aligned", support_seed=None, artifact_manifest_path=str(manifest),
                           optimizer_name="adamw", protocol="H01-GSELECT", method_name="h01-importance",
                           gselect_arm="importance", support_provenance=record, bf16=True, save_model=True,
                           admissible_calibration_units=["pool"])

    def test_new_gselect_checkpoint_carries_the_provenance_its_protocol_requires(self):
        """D2/D3: a checkpoint train() writes has every required field, including its effective split."""
        from fine_tuning.selection import qualification

        out = Path(self.tmp.name) / "saved"
        self._gselect_save(out)
        metadata = json.loads((out / qualification.METADATA_NAME).read_text())
        self.assertEqual(qualification.missing_required(metadata), [])
        self.assertEqual(metadata["validation_split"], split_identity([], 0, 42))
        self.assertEqual(metadata["admissible_calibration_units"], ["pool"])
        self.assertEqual(metadata["support_provenance"]["calibration"]["unit"], "pool")
        # incomplete G-SELECT metadata is refused before anything is written
        bad = Path(self.tmp.name) / "refused"
        drop = lambda *a: {k: v for k, v in real(*a).items() if k != "validation_split"}  # noqa: E731
        real = finetune._gselect_metadata
        with mock.patch.object(finetune, "_gselect_metadata", drop), \
                self.assertRaisesRegex(RuntimeError, "lacks required provenance"):
            self._gselect_save(bad)
        self.assertFalse((bad / qualification.METADATA_NAME).exists())


if __name__ == "__main__":
    unittest.main()
