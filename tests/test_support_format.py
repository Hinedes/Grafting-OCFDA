"""CPU-only tests for G-SELECT support serialization and validation."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fine_tuning.graft.support_format import (
    SUPPORT_FORMAT,
    assert_support_matches_model,
    canonical_support,
    read_support,
    support_parameter_map,
    support_sha256,
    support_total_parameters,
    validate_support_payload,
    write_support,
)


def small_payload():
    supports = {
        "0": {"gate_proj": [3, 0], "up_proj": [0, 3], "down_proj": [3, 0]},
        "1": {"gate_proj": [1, 5], "up_proj": [5, 1], "down_proj": [1, 5]},
    }
    return canonical_support(
        supports,
        num_layers=2,
        hidden_size=4,
        intermediate_size=6,
        k=2,
        geometry="aligned",
    )


class SupportFormatTests(unittest.TestCase):
    def test_canonical_sorts_and_hashes(self):
        payload = small_payload()
        self.assertEqual(payload["format"], SUPPORT_FORMAT)
        self.assertEqual(payload["supports"]["0"]["gate_proj"], [0, 3])
        self.assertEqual(len(support_sha256(payload)), 64)
        self.assertEqual(support_sha256(payload), support_sha256(validate_support_payload(payload)))

    def test_round_trip_and_tamper(self):
        payload = small_payload()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "support.json"
            digest = write_support(path, payload)
            loaded = read_support(path)
            self.assertEqual(loaded, payload)
            self.assertEqual(digest, support_sha256(payload))
            data = json.loads(path.read_text())
            data["support"]["supports"]["0"]["gate_proj"][0] = 1
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                read_support(path)

    def test_duplicates_rejected(self):
        supports = {"0": {"gate_proj": [1, 1], "up_proj": [1, 1], "down_proj": [1, 1]}}
        with self.assertRaises(ValueError):
            canonical_support(
                supports, num_layers=1, hidden_size=4, intermediate_size=6, k=2
            )

    def test_bounds_rejected(self):
        supports = {"0": {"gate_proj": [0, 6], "up_proj": [0, 6], "down_proj": [0, 6]}}
        with self.assertRaises(ValueError):
            canonical_support(
                supports, num_layers=1, hidden_size=4, intermediate_size=6, k=2
            )

    def test_missing_layer_rejected(self):
        supports = {"0": {"gate_proj": [0, 1], "up_proj": [0, 1], "down_proj": [0, 1]}}
        with self.assertRaises(ValueError):
            canonical_support(
                supports, num_layers=2, hidden_size=4, intermediate_size=6, k=2
            )

    def test_alignment_rejected(self):
        supports = {
            "0": {"gate_proj": [0, 1], "up_proj": [0, 2], "down_proj": [0, 1]}
        }
        with self.assertRaises(ValueError):
            canonical_support(
                supports, num_layers=1, hidden_size=4, intermediate_size=6, k=2
            )

    def test_parameter_map(self):
        payload = small_payload()
        entries = support_parameter_map(payload)
        self.assertEqual(len(entries), 6)
        self.assertEqual(entries[0]["name"], "model.layers.0.mlp.gate_proj.graft_delta")
        self.assertEqual(entries[0]["shape"], [2, 4])
        self.assertEqual(entries[2]["shape"], [4, 2])
        self.assertEqual(entries[-1]["flat_end"], 48)
        self.assertEqual(support_total_parameters(payload), 48)

    def test_full_frozen_shape(self):
        supports = {}
        for layer in range(16):
            indices = list(range(57))
            supports[str(layer)] = {
                "gate_proj": indices,
                "up_proj": indices,
                "down_proj": indices,
            }
        payload = canonical_support(
            supports,
            num_layers=16,
            hidden_size=2048,
            intermediate_size=8192,
            k=57,
        )
        self.assertEqual(support_total_parameters(payload), 5_603_328)

    def test_assert_matches_model(self):
        payload = small_payload()
        layer = SimpleNamespace(
            mlp=SimpleNamespace(
                gate_proj=SimpleNamespace(weight=SimpleNamespace(shape=(6, 4))),
                up_proj=SimpleNamespace(weight=SimpleNamespace(shape=(6, 4))),
                down_proj=SimpleNamespace(weight=SimpleNamespace(shape=(4, 6))),
            )
        )
        model = SimpleNamespace(
            model=SimpleNamespace(layers=[layer, layer]),
            config=SimpleNamespace(hidden_size=4, intermediate_size=6),
        )
        assert_support_matches_model(model, payload)

    def test_assert_rejects_wrong_shape(self):
        payload = small_payload()
        layer = SimpleNamespace(
            mlp=SimpleNamespace(
                gate_proj=SimpleNamespace(weight=SimpleNamespace(shape=(5, 4))),
                up_proj=SimpleNamespace(weight=SimpleNamespace(shape=(6, 4))),
                down_proj=SimpleNamespace(weight=SimpleNamespace(shape=(4, 6))),
            )
        )
        model = SimpleNamespace(
            model=SimpleNamespace(layers=[layer, layer]),
            config=SimpleNamespace(hidden_size=4, intermediate_size=6),
        )
        with self.assertRaises(ValueError):
            assert_support_matches_model(model, payload)

    def test_extra_layer_rejected(self):
        payload = small_payload()
        payload["supports"]["2"] = payload["supports"]["0"]
        with self.assertRaises(ValueError):
            validate_support_payload(payload)


if __name__ == "__main__":
    unittest.main()
