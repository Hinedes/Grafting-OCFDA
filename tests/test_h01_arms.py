"""CPU tests: scorer precision semantics and signed retention, G-SELECT arm identity and provenance, training
determinism policy and arm validation in train()."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import fine_tuning.train.finetune as finetune  # noqa: E402
import tests.test_h01_ocfda_coupling as C  # noqa: E402
from fine_tuning.selection import h01_arms
from fine_tuning.train import h01_train
from fine_tuning.protocol.h01_objective import count_labels  # noqa: E402
from fine_tuning.selection.h01_scorer import score_batches  # noqa: E402
from fine_tuning.graft.h01_support import canonical_support, read_support, support_sha256  # noqa: E402
from fine_tuning.graft.ocfda import generate_supports  # noqa: E402

SHAPE = dict(num_layers=C.LAYERS, hidden_size=C.HIDDEN, intermediate_size=C.INTERMEDIATE)


class ScorerPrecisionAndRetention(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host = C.build_host()
        cls.batches = [C.make_batch(rows) for rows in C.RAW_BATCHES]
        cls.total = sum(count_labels(b["labels"]) for b in cls.batches)
        cls.host_g = C.host_grads(cls.host, cls.batches, cls.total)

    def test_float64_scorer_matches_float64_autograd(self):
        s64 = score_batches(self.host, self.batches, dtype=torch.float64, **SHAPE).scores
        s32 = score_batches(self.host, self.batches, **SHAPE).scores
        ref = torch.stack([C.scorer_norms(self.host_g, layer) for layer in range(C.LAYERS)])
        self.assertEqual((s64.dtype, s32.dtype), (torch.float64, torch.float32))
        torch.testing.assert_close(s64, ref, rtol=1e-12, atol=1e-15)
        self.assertFalse(torch.equal(s32.double(), s64))  # the dtype argument now governs the products
        torch.testing.assert_close(s32.double(), ref, rtol=C.F32_RTOL, atol=C.F32_ATOL)

    def test_unsupported_scorer_dtype_rejected(self):
        with self.assertRaisesRegex(ValueError, "dtype must be one of"):
            score_batches(self.host, self.batches, dtype=torch.bfloat16, **SHAPE)

    def test_retained_signed_gradients_equal_host_weight_slices(self):
        keep = {0: [7, 1], 1: [23]}
        result = score_batches(self.host, self.batches, dtype=torch.float64, retain_channels=keep, **SHAPE)
        for layer, channels in keep.items():
            entry = result.retained[layer]
            self.assertEqual(entry["channels"], sorted(channels))
            idx = torch.tensor(sorted(channels))
            torch.testing.assert_close(entry["gate_proj"], self.host_g[(layer, "gate_proj")][idx], rtol=0, atol=1e-15)
            torch.testing.assert_close(entry["up_proj"], self.host_g[(layer, "up_proj")][idx], rtol=0, atol=1e-15)
            torch.testing.assert_close(entry["down_proj"], self.host_g[(layer, "down_proj")][:, idx], rtol=0,
                                       atol=1e-15)

    def test_callable_retention_sees_the_returned_scores(self):
        seen = []
        result = score_batches(self.host, self.batches, retain_channels=lambda s: seen.append(s.clone()) or {0: [2]},
                               **SHAPE)
        self.assertTrue(torch.equal(seen[0], result.scores))
        self.assertEqual(list(result.retained), [0])


class ArmIdentity(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_random_arm_is_ocfdas_own_draw_and_is_verified(self):
        manifest = h01_arms.write_random_support(self.dir / "r", 7003, **SHAPE, k=C.K)
        payload = read_support(self.dir / "r" / "support.json")
        expected = canonical_support(generate_supports(intermediate_size=C.INTERMEDIATE, num_layers=C.LAYERS, k=C.K,
                                                       geometry="aligned", support_seed=7003), **SHAPE, k=C.K)
        self.assertEqual(payload, expected)
        record = h01_arms.support_provenance("random", payload, manifest)
        self.assertEqual((record["arm"], record["seed"], record["support_sha256"]),
                         ("random", 7003, support_sha256(payload)))
        with self.assertRaisesRegex(ValueError, "declared seed"):
            h01_arms.support_provenance("random", payload, dict(manifest, seed=7004))
        with self.assertRaisesRegex(ValueError, "scoring manifest"):
            h01_arms.support_provenance("importance", payload, manifest)

    def test_scored_arms_require_matching_selection_and_calibration_custody(self):
        payload = canonical_support(generate_supports(intermediate_size=C.INTERMEDIATE, num_layers=C.LAYERS, k=C.K,
                                                      geometry="aligned", support_seed=1), **SHAPE, k=C.K)
        meta = {"selection": "top", "calibration": {"manifest_sha256": "m", "unit": "subset_0", "unit_sha256": "u"}}
        manifest = {"format": "h01-score-manifest-v1", "support_sha256": support_sha256(payload), "metadata": meta}
        self.assertEqual(h01_arms.support_provenance("importance", payload, manifest)["calibration"]["unit"],
                         "subset_0")
        with self.assertRaisesRegex(ValueError, "selection"):
            h01_arms.support_provenance("low", payload, manifest)
        with self.assertRaisesRegex(ValueError, "calibration unit"):
            h01_arms.support_provenance("importance", payload,
                                        dict(manifest, metadata={"selection": "top", "calibration": {"file": "x"}}))
        with self.assertRaisesRegex(ValueError, "names support"):
            h01_arms.support_provenance("importance", payload, dict(manifest, support_sha256="0" * 64))

    def test_scored_support_is_verified_against_its_recorded_scores(self):
        """G6a: the file path h01_train uses checks scores.pt and re-derives the support from it."""
        from fine_tuning.selection.h01_scorer import select_supports, write_scoring_artifacts

        scores = torch.arange(C.LAYERS * C.INTERMEDIATE, dtype=torch.float32).reshape(C.LAYERS, C.INTERMEDIATE) % 7
        meta = {"selection": "top", "calibration": {"manifest_sha256": "m", "unit": "subset_0", "unit_sha256": "u"}}
        top = select_supports(scores, k=C.K, **SHAPE)
        write_scoring_artifacts(self.dir / "s", scores, top, metadata=meta)
        load = lambda d, arm="importance": h01_arms.load_support_with_provenance(arm, d / "support.json",
                                                                                 d / "manifest.json")
        payload, record = load(self.dir / "s")
        self.assertIs(record["scores_verified"], True)
        h01_arms.check_record("importance", record)
        # a manifest that names a support which is not the top-k of its scores
        bottom = select_supports(-scores, k=C.K, **SHAPE)
        write_scoring_artifacts(self.dir / "x", scores, bottom, metadata=meta)
        with self.assertRaisesRegex(ValueError, "not the top-k selection of its recorded scores"):
            load(self.dir / "x")
        # the low arm is the bottom-k selection of the same scores
        write_scoring_artifacts(self.dir / "b", scores, bottom, metadata=dict(meta, selection="bottom"))
        self.assertIs(load(self.dir / "b", "low")[1]["scores_verified"], True)
        # scores replaced after the manifest was written
        torch.save(scores + 1, self.dir / "s" / "scores.pt")
        with self.assertRaisesRegex(ValueError, "scores_sha256"):
            load(self.dir / "s")
        (self.dir / "s" / "scores.pt").unlink()
        with self.assertRaisesRegex(ValueError, "requires the scores file"):
            load(self.dir / "s")
        with self.assertRaisesRegex(ValueError, "complete support provenance"):  # unverified record
            h01_arms.check_record("importance", dict(record, scores_verified=None))

    def test_h01_train_records_the_declared_arm(self):
        manifest = h01_arms.write_random_support(self.dir / "r", 7001, **SHAPE, k=C.K)
        seen = {}
        argv = ["h01_train", "--model", "m", "--train-data", "d.json", "--artifact-manifest", "a.json",
                "--support-json", str(self.dir / "r" / "support.json"), "--support-manifest",
                str(self.dir / "r" / "manifest.json"), "--arm", "random", "--output-dir", str(self.dir), "--seed", "1"]
        with mock.patch.object(h01_train, "train", lambda **k: seen.update(k)), mock.patch.object(sys, "argv", argv):
            h01_train.main()
        self.assertEqual((seen["method_name"], seen["gselect_arm"]), ("h01-random", "random"))
        self.assertEqual(seen["support_provenance"]["support_sha256"], manifest["support_sha256"])
        with mock.patch.object(sys, "argv", [a for a in argv if a not in ("--arm", "random")]):
            with self.assertRaises(SystemExit):
                h01_train.main()


class TrainingDeterminismAndArmValidation(unittest.TestCase):
    SUPPORTS = {"0": {"gate_proj": [0], "up_proj": [0], "down_proj": [0]}}

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.manifest = str(Path(self.tmp.name) / "manifest.json")
        Path(self.manifest).write_text(json.dumps({"protocol": "B1-OCFDA", "model": "unused", "model_revision": "",
                                                   "tokenizer_revision": ""}))

    def tearDown(self):
        self.tmp.cleanup()

    def _train(self, determinism, **kwargs):
        class _Load(Exception):
            pass

        def fail(*args, **kw):
            raise _Load()

        with mock.patch.object(finetune, "_h01_determinism", determinism), \
                mock.patch.object(finetune.AutoModelForCausalLM, "from_pretrained", side_effect=fail), \
                mock.patch.object(finetune.AutoTokenizer, "from_pretrained", side_effect=fail), \
                mock.patch.object(finetune, "load_dataset", side_effect=fail):
            try:
                finetune.train(base_model="unused", **kwargs)
            except _Load:
                return "reached_load"

    def h01(self, **override):
        kwargs = dict(adapter_name="ocfda", protocol="H01-GSELECT", supports=self.SUPPORTS, l_intended=True,
                      support_seed=None, method_name="h01-random", gselect_arm="random",
                      support_provenance={"arm": "random", "support_sha256": "a" * 64, "seed": 7001,
                                          "support_manifest_format": h01_arms.RANDOM_MANIFEST_FORMAT},
                      artifact_manifest_path=self.manifest, optimizer_name="adamw", bf16=True)
        kwargs.update(override)
        return kwargs

    def test_h01_sets_the_determinism_policy_before_loading(self):
        policy = mock.Mock(return_value={})
        self.assertEqual(self._train(policy, **self.h01()), "reached_load")
        policy.assert_called_once_with()
        b1 = mock.Mock(return_value={})
        self._train(b1, adapter_name="ocfda", artifact_manifest_path=self.manifest, optimizer_name="adamw")
        b1.assert_not_called()

    def test_determinism_policy_values(self):
        before = (torch.are_deterministic_algorithms_enabled(), torch.backends.cuda.matmul.allow_tf32,
                  torch.backends.cudnn.allow_tf32)
        try:
            record = finetune._h01_determinism()
            self.assertTrue(torch.are_deterministic_algorithms_enabled())
            self.assertFalse(torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32)
            self.assertEqual(record["deterministic_algorithms"], True)
        finally:
            torch.use_deterministic_algorithms(before[0])
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before[1], before[2]

    def test_arm_validation_rejects_before_load(self):
        cases = [("requires gselect_arm", dict(gselect_arm=None)),
                 ("requires method_name='h01-random'", dict(method_name="h01-importance")),
                 ("support provenance", dict(support_provenance={"arm": "importance", "support_sha256": "a" * 64})),
                 ("support provenance", dict(support_provenance=None)),
                 # G6b: a hand-built record must be as complete as the one support_provenance returns
                 ("complete support provenance", dict(support_provenance={"arm": "random", "support_sha256": "a" * 64})),
                 ("complete support provenance", dict(support_provenance={
                     "arm": "random", "support_sha256": "a" * 64, "seed": "7001",
                     "support_manifest_format": h01_arms.RANDOM_MANIFEST_FORMAT})),
                 ("complete support provenance", dict(method_name="h01-importance", gselect_arm="importance",
                                                      support_provenance={"arm": "importance",
                                                                          "support_sha256": "a" * 64})),
                 # G6b: what H01 checkpoint admission requires at load is required before training
                 ("ocfda_geometry='aligned' and bf16=True", dict(ocfda_geometry="spread")),
                 ("ocfda_geometry='aligned' and bf16=True", dict(bf16=False))]
        for pattern, override in cases:
            with self.subTest(pattern=pattern), self.assertRaisesRegex(ValueError, pattern):
                self._train(mock.Mock(), **self.h01(**override))
        with self.assertRaisesRegex(ValueError, "require protocol='H01-GSELECT'"):
            self._train(mock.Mock(), adapter_name="ocfda", gselect_arm="random", artifact_manifest_path=self.manifest)

    def test_random_arm_is_redrawn_from_its_recorded_seed_after_supports_resolve(self):
        """G6b: a direct train() call cannot pair a random support with a seed that does not draw it."""

        class _Data(Exception):
            pass

        from transformers import LlamaConfig, LlamaForCausalLM

        shape = dict(num_layers=2, hidden_size=16, intermediate_size=64)  # B1 OCFDA fixes k=57
        payload, manifest = h01_arms.random_support(7001, **shape, k=57)
        good = h01_arms.support_provenance("random", payload, manifest)
        host = lambda *a, **k: LlamaForCausalLM(LlamaConfig(
            vocab_size=64, hidden_size=16, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
            num_key_value_heads=2))

        def run(provenance):
            with mock.patch.object(finetune, "_h01_determinism", mock.Mock(return_value={})), \
                    mock.patch.object(finetune.AutoModelForCausalLM, "from_pretrained", side_effect=host), \
                    mock.patch.object(finetune.AutoTokenizer, "from_pretrained", return_value=mock.MagicMock()), \
                    mock.patch.object(finetune, "load_dataset", side_effect=_Data()):
                try:
                    finetune.train(base_model="unused", **self.h01(supports=payload["supports"],
                                                                  support_provenance=provenance))
                except _Data:
                    return "reached_data"

        self.assertEqual(run(good), "reached_data")
        with self.assertRaisesRegex(ValueError, "not OCFDA's draw for its recorded seed"):
            run(dict(good, seed=7002))

if __name__ == "__main__":
    unittest.main()
