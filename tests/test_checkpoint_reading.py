"""READING: G-SELECT checkpoint admission checks k as a representation, not B1's protocol value 57 (owner O1b).

G-SELECT metadata stays a frozen *scientific* contract: ``qualification.qualify`` still reports a k other than 57 as
``not_qualified``. Only the reader stops conflating k=57 (B1's protocol value) with the OCFDA *format* requirement, which
is any 0 < k <= intermediate_size. A general (protocol-less) OCFDA format-version-1 checkpoint is read by representation:
its support mapping, k, geometry and optional seed are all reconstruction needs.
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import load_file
from transformers import LlamaConfig, LlamaForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fine_tuning.graft.graft_artifact import save_graft
from fine_tuning.graft.ocfda import get_ocfda_model
from fine_tuning.selection import qualification as A
from fine_tuning.selection.calibration import split_identity
from fine_tuning.train import checkpoints, finetune

SPLIT = split_identity(range(120), 120, 42)
DETERMINISM = {"deterministic_algorithms": True, "warn_only": False, "cuda_matmul_tf32": False, "cudnn_tf32": False,
               "cublas_workspace_config": ":4096:8"}


def base(arm):
    """What every OCFDA run's metadata carries (finetune.train), for a G-SELECT run of ``arm``."""

    return {"protocol": "H01-GSELECT", "method": f"h01-{arm}", "training_seed": 1, "bf16": True, "geometry": "aligned",
            "ocfda_k": 57, "support_sha256": "a" * 64, "target_modules": ["gate_proj", "up_proj", "down_proj"],
            "support_source": "explicit", "support_seed": None, "l_intended": True, "optimizer_name": "adamw",
            "weight_decay": 0.0}


def new_checkpoint(arm="importance", unit="subset_0", split=SPLIT, custody_split=SPLIT, declared=None):
    """Metadata as train() writes it: base fields plus finetune._gselect_metadata."""

    record = {"arm": arm, "support_sha256": "a" * 64, "support_manifest_sha256": "b" * 64,
              "support_manifest_format": "h01-score-manifest-v1", "scores_sha256": "c" * 64,
              "scores_verified": True, "custody_verified": True,
              "calibration": {"manifest_sha256": "m" * 64, "unit": unit, "unit_sha256": "u" * 64,
                              "source_sha256": "s" * 64, "validation": custody_split}}
    return dict(base(arm), **finetune._gselect_metadata(arm, record, DETERMINISM, split, declared))


class ProtocolKIsAValue(unittest.TestCase):
    """(a), (b), (c): a valid G-SELECT metadata dict is read for any positive int k, and still not qualified off-contract."""

    def test_reader_admits_a_k_other_than_b1s_57(self):
        checkpoints._validate_gselect_metadata(dict(new_checkpoint(), ocfda_k=16))
        checkpoints._validate_gselect_metadata(dict(new_checkpoint(), ocfda_k=57))

    def test_reader_refuses_k_that_is_not_a_positive_int(self):
        for k in (0, -1, "57", True, None):
            with self.subTest(k=k):
                with self.assertRaisesRegex(RuntimeError, "G-SELECT checkpoint OCFDA metadata"):
                    checkpoints._validate_gselect_metadata(dict(new_checkpoint(), ocfda_k=k))

    def test_k16_metadata_is_still_not_qualified_by_the_gselect_contract(self):
        verdict = A.qualify(dict(new_checkpoint(), ocfda_k=16))
        self.assertEqual(verdict["verdict"], "not_qualified")
        self.assertIn("ocfda_k", [m["field"] for m in verdict["mismatched"]])

    def test_k57_metadata_is_still_admitted_and_still_qualifies(self):
        meta = new_checkpoint()
        checkpoints._validate_gselect_metadata(meta)
        self.assertEqual(A.qualify(meta, dict(A.GSELECT_CONTRACT, admissible_units=["subset_0"]))["verdict"], "qualified")


class ProtocolLessOcfdaIsReadByRepresentation(unittest.TestCase):
    """(d), (e): a general (protocol null) checkpoint round-trips; an unknown protocol string is still refused."""

    def build(self, root: Path, protocol=None, support_seed=5, k=16):
        config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=32)
        torch.manual_seed(0)
        base_model = LlamaForCausalLM(config)
        base_dir = root / "base"
        base_model.save_pretrained(str(base_dir))
        model = get_ocfda_model(base_model, geometry="aligned", support_seed=support_seed, k=k)
        with torch.no_grad():
            model.ocfda_wrappers[0].graft_delta.copy_(torch.arange(model.ocfda_wrappers[0].graft_delta.numel(),
                                                                   dtype=model.ocfda_wrappers[0].graft_delta.dtype
                                                                   ).reshape_as(model.ocfda_wrappers[0].graft_delta))
        checkpoint_dir = root / "checkpoint"
        extra = {"protocol": protocol, "training_seed": 0, "bf16": False, "format_version": 1,
                 "method": "ocfda-general", "adapter_name": "ocfda", "base_model": str(base_dir),
                 "target_modules": ["gate_proj", "up_proj", "down_proj"],
                 "ocfda_trainable_scalars": model.optimizer_trainable_params, "geometry": "aligned",
                 "support_seed": support_seed}
        save_graft(model, str(checkpoint_dir), extra_metadata=extra, legacy_checkpoint=True)
        return base_dir, checkpoint_dir

    def test_general_ocfda_checkpoint_round_trips_without_a_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            _base_dir, checkpoint_dir = self.build(Path(tmp))
            expected = {name: tensor for name, tensor in
                        load_file(str(checkpoint_dir / "model.safetensors")).items() if "graft_delta" in name}
            self.assertTrue(expected)
            with mock.patch.object(checkpoints, "AutoTokenizer") as tokenizer:
                tokenizer.from_pretrained.return_value = mock.MagicMock()
                model, _tok, metadata = checkpoints.load_checkpoint(str(checkpoint_dir), dtype="fp32", device_map=None)
            self.assertIsNone(metadata.get("protocol"))
            loaded = {name: tensor for name, tensor in model.state_dict().items() if "graft_delta" in name}
            self.assertEqual(sorted(loaded), sorted(expected))
            for name in sorted(expected):
                self.assertTrue(torch.equal(loaded[name], expected[name]), name)

    def test_unknown_protocol_string_is_still_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "supertuning_config.json").write_text(json.dumps(
                {"format_version": 1, "adapter_name": "ocfda", "protocol": "SOMETHING-ELSE"}), encoding="utf-8")
            with mock.patch.object(checkpoints, "AutoTokenizer") as tokenizer:
                tokenizer.from_pretrained.return_value = mock.MagicMock()
                with self.assertRaisesRegex(RuntimeError, "OCFDA checkpoints require B1 or G-SELECT protocol metadata"):
                    checkpoints.load_checkpoint(str(root), dtype="fp32", device_map=None)


if __name__ == "__main__":
    unittest.main()
