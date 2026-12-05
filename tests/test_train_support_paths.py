"""CPU-only regression tests for the historical B1 path and G-SELECT opt-in."""

import inspect
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fine_tuning.train import finetune
from fine_tuning.train.finetune import train
from fine_tuning.selection.arm_checkpoint_admission import _validate_gselect_metadata, _verify_gselect_support_hash
from fine_tuning.graft.support_format import (
    assert_support_matches_model,
    canonical_support,
    support_sha256,
)
from fine_tuning.graft.ocfda import generate_supports, get_ocfda_model


class TinyMlp(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.gate_proj = torch.nn.Linear(4, 6, bias=False)
        self.up_proj = torch.nn.Linear(4, 6, bias=False)
        self.down_proj = torch.nn.Linear(6, 4, bias=False)


class TinyLayer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = TinyMlp()


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([TinyLayer(), TinyLayer()])
        self.config = SimpleNamespace(hidden_size=4, intermediate_size=6)


class TrainSupportPathTests(unittest.TestCase):
    def test_train_defaults_preserve_b1(self):
        signature = inspect.signature(train)
        self.assertIs(signature.parameters["l_intended"].default, False)
        self.assertIsNone(signature.parameters["supports"].default)
        # corrected (owner section 3): train() carries no protocol by default; B1 is preserved because its driver
        # declares it (test_experiment_config.test_driver_declares_b1_for_its_ocfda_runs)
        self.assertIsNone(signature.parameters["protocol"].default)
        self.assertEqual(signature.parameters["support_seed"].default, 0)

    def test_seeded_support_path_unchanged(self):
        model = get_ocfda_model(
            TinyModel(), geometry="aligned", support_seed=7, k=2
        )
        expected = generate_supports(
            intermediate_size=6, num_layers=2, k=2, geometry="aligned", support_seed=7
        )
        self.assertEqual(model.ocfda_supports, expected)
        self.assertEqual(model.ocfda_support_seed, 7)

    def test_explicit_support_path(self):
        expected = generate_supports(
            intermediate_size=6, num_layers=2, k=2, geometry="aligned", support_seed=7
        )
        payload = canonical_support(
            expected,
            num_layers=2,
            hidden_size=4,
            intermediate_size=6,
            k=2,
        )
        model = get_ocfda_model(
            TinyModel(),
            geometry="aligned",
            support_seed=None,
            k=2,
            supports=payload["supports"],
            verify_supports_against_seed=False,
        )
        self.assertEqual(model.ocfda_supports, payload["supports"])
        assert_support_matches_model(model, payload)

    def test_explicit_support_parameter_mask(self):
        expected = generate_supports(
            intermediate_size=6, num_layers=2, k=2, geometry="aligned", support_seed=7
        )
        payload = canonical_support(
            expected,
            num_layers=2,
            hidden_size=4,
            intermediate_size=6,
            k=2,
        )
        model = get_ocfda_model(
            TinyModel(),
            geometry="aligned",
            support_seed=None,
            k=2,
            supports=payload["supports"],
            verify_supports_against_seed=False,
        )
        self.assertEqual(model.optimizer_trainable_params, 48)
        for index, wrapper in enumerate(model.ocfda_wrappers):
            layer = index // 3
            expected_indices = payload["supports"][str(layer)][wrapper.projection]
            self.assertEqual(wrapper.graft_support.tolist(), expected_indices)
            if wrapper.projection in {"gate_proj", "up_proj"}:
                self.assertEqual(tuple(wrapper.graft_delta.shape), (2, 4))
            else:
                self.assertEqual(tuple(wrapper.graft_delta.shape), (4, 2))

    def test_explicit_supports_require_ocfda(self):
        with self.assertRaises(ValueError):
            train(adapter_name="lora", supports={"0": {}})

    def _assert_train_rejects_before_load(self, pattern, **kwargs):
        def fail_load(*args, **kwargs):
            raise AssertionError("model load reached")

        with mock.patch.object(
            finetune.AutoModelForCausalLM, "from_pretrained", side_effect=fail_load
        ), mock.patch.object(
            finetune.AutoTokenizer, "from_pretrained", side_effect=fail_load
        ), mock.patch.object(finetune, "load_dataset", side_effect=fail_load):
            with self.assertRaisesRegex(ValueError, pattern):
                train(base_model="unused", **kwargs)

    def test_protocol_validation_rejects_before_load(self):
        supports = {"0": {"gate_proj": [0], "up_proj": [0], "down_proj": [0]}}
        cases = [
            ("require protocol='H01-GSELECT'", dict(adapter_name="ocfda", supports=supports)),
            ("requires explicit supports", dict(adapter_name="ocfda", protocol="H01-GSELECT", l_intended=True, support_seed=None)),
            ("requires l_intended=True", dict(adapter_name="ocfda", protocol="H01-GSELECT", supports=supports, l_intended=False, support_seed=None)),
            ("requires support_seed=None", dict(adapter_name="ocfda", protocol="H01-GSELECT", supports=supports, l_intended=True, support_seed=0)),
            ("requires adapter_name='ocfda'", dict(adapter_name="lora", protocol="H01-GSELECT", supports=None, l_intended=True, support_seed=None)),
            ("unknown protocol 'X'", dict(adapter_name="ocfda", protocol="X")),
            ("require protocol='H01-GSELECT'", dict(adapter_name="ocfda", l_intended=True)),
        ]
        for pattern, kwargs in cases:
            with self.subTest(pattern=pattern):
                self._assert_train_rejects_before_load(pattern, **kwargs)

    def test_support_hash_verification(self):
        expected = generate_supports(
            intermediate_size=6, num_layers=2, k=2, geometry="aligned", support_seed=7
        )
        payload = canonical_support(
            expected, num_layers=2, hidden_size=4, intermediate_size=6, k=2
        )
        model = get_ocfda_model(
            TinyModel(),
            geometry="aligned",
            support_seed=None,
            k=2,
            supports=payload["supports"],
            verify_supports_against_seed=False,
        )
        metadata = {
            "ocfda_k": 2,
            "geometry": "aligned",
            "support_sha256": support_sha256(payload),
        }
        _verify_gselect_support_hash(model, metadata)
        metadata["support_sha256"] = "0" * 64
        with self.assertRaises(RuntimeError):
            _verify_gselect_support_hash(model, metadata)

    def test_gselect_metadata_validation(self):
        valid = {
            "method": "h01-importance",
            "geometry": "aligned",
            "target_modules": ["gate_proj", "up_proj", "down_proj"],
            "ocfda_k": 57,
            "support_source": "explicit",
            "support_seed": None,
            "support_sha256": "a" * 64,
            "l_intended": True,
            "optimizer_name": "adamw",
            "weight_decay": 0.0,
            "bf16": True,
            "training_seed": 2001,
            "gselect_arm": "importance",
            "support_provenance": {"arm": "importance", "support_sha256": "a" * 64},
            "determinism": {"deterministic_algorithms": True},
        }
        _validate_gselect_metadata(valid)
        _validate_gselect_metadata(dict(valid, method="h01-random", gselect_arm="random",
                                    support_provenance={"arm": "random", "support_sha256": "a" * 64}))
        for key, value in (
            ("gselect_arm", "random"),
            ("gselect_arm", None),
            ("support_provenance", {"arm": "importance", "support_sha256": "b" * 64}),
            ("support_provenance", None),
            ("determinism", {"deterministic_algorithms": False}),
            ("support_sha256", "bad"),
            ("l_intended", False),
            ("support_seed", 9001),
            ("method", "ocfda-aligned"),
            ("target_modules", ["gate_proj"]),
        ):
            invalid = dict(valid)
            invalid[key] = value
            with self.assertRaises(RuntimeError):
                _validate_gselect_metadata(invalid)

    def test_seeded_verification_still_rejects_mismatch(self):
        mismatched = {
            "0": {"gate_proj": [0, 1], "up_proj": [0, 1], "down_proj": [0, 1]},
            "1": {"gate_proj": [0, 1], "up_proj": [0, 1], "down_proj": [0, 1]},
        }
        with self.assertRaises(ValueError):
            get_ocfda_model(
                TinyModel(),
                geometry="aligned",
                support_seed=7,
                k=2,
                supports=mismatched,
                verify_supports_against_seed=True,
            )


if __name__ == "__main__":
    unittest.main()
