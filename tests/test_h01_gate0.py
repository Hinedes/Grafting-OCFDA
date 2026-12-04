"""CPU tests for the G-SELECT Gate 0 apparatus: calibration custody, scoring-CLI custody, the FP64 finite-difference
reference, and the Gate 0 plan, metrics and verdict."""

import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch
from transformers import LlamaConfig

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import tests.test_h01_ocfda_coupling as C  # noqa: E402
from fine_tuning.protocol import h01_gate0
from fine_tuning.selection import h01_arms, h01_calibration, h01_fd
from fine_tuning.protocol.h01_objective import count_labels  # noqa: E402
from fine_tuning.selection.h01_scorer import score_batches, select_supports  # noqa: E402
from fine_tuning.graft.h01_support import read_support, write_support  # noqa: E402

SHAPE = dict(num_layers=C.LAYERS, hidden_size=C.HIDDEN, intermediate_size=C.INTERMEDIATE)


class CalibrationCustody(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = h01_calibration.build_manifest()
        cls.tmp = tempfile.TemporaryDirectory()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_design_sizes_and_reserve(self):
        sizes = self.manifest["checks"]["unit_sizes"]
        self.assertEqual(sizes["pool"], 1536)
        self.assertEqual([sizes[f"subset_{k}"] for k in range(6)], [170] * 6)
        self.assertEqual((sizes["diagnostic"], sizes["reserve"], sizes["fd_probe"]), (512, 4, 8))
        self.assertEqual(h01_calibration.RESERVE_SIZE, (1536 - 512) % 6)
        self.assertEqual(len([u for u in sizes if u.startswith("ncurve_")]), 25)
        self.assertEqual(self.manifest["checks"]["heldout_overlap"], 0)

    def test_validation_indices_are_finetunes_split(self):
        from datasets import load_dataset

        data = load_dataset("json", data_files=h01_calibration.DEFAULT_TRAIN_DATA)["train"]
        test = data.train_test_split(test_size=120, shuffle=True, seed=42)["test"]  # exactly train()'s call
        records = json.loads(Path(h01_calibration.DEFAULT_TRAIN_DATA).read_text())
        by_index = sorted(json.dumps(records[i], sort_keys=True) for i in self.manifest["validation"]["indices"])
        self.assertEqual(by_index, sorted(json.dumps({k: r[k] for k in records[0]}, sort_keys=True) for r in test))
        self.assertFalse(set(self.manifest["units"]["pool"]) & set(self.manifest["validation"]["indices"]))

    def test_manifest_is_reproducible_and_round_trips(self):
        again = h01_calibration.build_manifest(validation_indices=self.manifest["validation"]["indices"])
        self.assertEqual(h01_calibration.manifest_sha256(again), h01_calibration.manifest_sha256(self.manifest))
        path = Path(self.tmp.name) / "calibration.json"
        digest = h01_calibration.write_manifest(path, self.manifest)
        self.assertEqual(h01_calibration.manifest_sha256(h01_calibration.read_manifest(path)), digest)

    def test_partition_violations_are_rejected(self):
        bad = json.loads(json.dumps(self.manifest))
        bad["units"]["subset_0"][0] = bad["units"]["diagnostic"][0]
        with self.assertRaises(ValueError):
            h01_calibration.check_manifest(bad)
        bad = json.loads(json.dumps(self.manifest))
        bad["units"]["fd_probe"][0] = bad["units"]["subset_1"][0]
        with self.assertRaises(ValueError):
            h01_calibration.check_manifest(bad)

    def test_materialize_verifies_source_and_items(self):
        records = h01_calibration.materialize(self.manifest, "subset_2")
        self.assertEqual(len(records), 170)
        with self.assertRaisesRegex(ValueError, "never materialized"):
            h01_calibration.materialize(self.manifest, "reserve")
        source = json.loads(Path(h01_calibration.DEFAULT_TRAIN_DATA).read_text())
        source[self.manifest["units"]["subset_2"][0]]["output"] += " tampered"
        tampered = Path(self.tmp.name) / "math_17k.json"
        tampered.write_text(json.dumps(source))
        with self.assertRaisesRegex(ValueError, "source file"):
            h01_calibration.materialize(self.manifest, "subset_2", str(tampered))
        forged = json.loads(json.dumps(self.manifest))
        forged["source"]["sha256"] = h01_calibration._sha256(tampered.read_bytes())
        with self.assertRaisesRegex(ValueError, "recorded hash"):
            h01_calibration.materialize(forged, "subset_2", str(tampered))

    def test_validation_split_record_is_rechecked(self):
        """G6c: the split the pool excludes is re-checked on read and recomputed against the source on use."""
        for field, value in (("size", 121), ("indices_sha256", "0" * 64)):
            bad = json.loads(json.dumps(self.manifest))
            bad["validation"][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "not self-consistent"):
                h01_calibration.check_manifest(bad)
        # a record naming another seed for the same indices: refused where 120/42 is declared, and on use
        bad = json.loads(json.dumps(self.manifest))
        bad["validation"]["split_seed"] = 43
        h01_calibration.check_manifest(bad)  # self-consistent on its face
        with self.assertRaisesRegex(ValueError, "declared split is 120/42"):
            h01_calibration.check_manifest(bad, split=(120, 42))
        with self.assertRaisesRegex(ValueError, "not train\\(\\)'s split"):
            h01_calibration.materialize(bad, "subset_2")
        h01_calibration.check_manifest(self.manifest, split=(120, 42))
        # a self-consistent record of the wrong split: swap one held-out index for one outside pool and split
        forged = json.loads(json.dumps(self.manifest))
        taken = set(forged["units"]["pool"]) | set(forged["validation"]["indices"])
        outside = next(i for i in range(forged["source"]["records"]) if i not in taken)
        forged["validation"]["indices"] = sorted(forged["validation"]["indices"][1:] + [outside])
        forged["validation"]["indices_sha256"] = h01_calibration._sha256(
            h01_calibration._canonical(forged["validation"]["indices"]))
        h01_calibration.check_manifest(forged)
        with self.assertRaisesRegex(ValueError, "not train\\(\\)'s split"):
            h01_calibration.materialize(forged, "subset_2")

    def test_materialize_reestablishes_the_heldout_guarantee(self):
        """O1c: the held-out check build_manifest made is made again where the calibration records are used."""
        bench = Path(self.tmp.name) / "bench"
        (bench / "bench0").mkdir(parents=True)
        (bench / "bench0" / "test.json").write_text(json.dumps([{"instruction": "an item training does not hold"}]))
        clean = h01_calibration.build_manifest(dataset_dir=str(bench))
        self.assertEqual(clean["heldout_benchmarks"]["records"], {"bench0": 1})
        source = json.loads(Path(h01_calibration.DEFAULT_TRAIN_DATA).read_text())
        unit = clean["units"]["subset_0"]
        self.assertEqual(h01_calibration.materialize(clean, "subset_0"), [source[i] for i in unit])
        grown = Path(self.tmp.name) / "grown"
        (grown / "bench0").mkdir(parents=True)
        (grown / "bench0" / "test.json").write_text(json.dumps([{"instruction": "an item training does not hold"},
                                                                {"instruction": "one more held-out item"}]))
        with self.assertRaisesRegex(ValueError, "held-out benchmarks differ"):
            h01_calibration.materialize(clean, "subset_0", heldout_dataset_dir=str(grown))
        # ``audit_overlap`` files a benchmark item that duplicates a source item as overlap, never as held-out, so a
        # genuine directory cannot put a calibration item in the held-out set: the refusal is driven through the
        # mechanism, with the recorded counts kept, which is the only state a historical manifest's count check lets
        # through. (O2b's benchmark hashes catch this same tampering as a content change of the new manifest.)
        poisoned = source[unit[0]]["instruction"]
        real = h01_calibration.audit_overlap

        def heldout_holding_a_calibration_item(train_data, dataset_dir):
            report, heldout = real(train_data, dataset_dir)
            name = sorted(heldout)[0]
            return report, {name: [{"instruction": poisoned}] + heldout[name][1:]}

        historical = json.loads(json.dumps(clean))
        del historical["heldout_benchmarks"]["sha256"]
        with mock.patch.object(h01_calibration, "audit_overlap", heldout_holding_a_calibration_item):
            with self.assertRaisesRegex(ValueError, "held-out benchmarks differ"):
                h01_calibration.materialize(clean, "subset_0")
            with self.assertRaisesRegex(ValueError, "overlap the held-out benchmarks: \\[%d" % unit[0]):
                h01_calibration.materialize(historical, "subset_0")
            self.assertEqual(len(h01_calibration.materialize(historical, "subset_1")), 170)  # one unit at a time
        self.assertEqual(len(h01_calibration.materialize(clean, "subset_1")), 170)  # and with the real audit

    def test_heldout_identity_is_the_content_hash_of_a_new_manifest(self):
        """O2b: a benchmark whose content changes with the same count is refused; a historical manifest keeps counts."""
        bench = Path(self.tmp.name) / "hashbench"
        (bench / "bench0").mkdir(parents=True)
        (bench / "bench0" / "test.json").write_text(json.dumps([{"instruction": "o2b held-out item one"}]))
        manifest = h01_calibration.build_manifest(dataset_dir=str(bench))
        _, heldout = h01_calibration.audit_overlap(h01_calibration.DEFAULT_TRAIN_DATA, str(bench))
        self.assertEqual(manifest["heldout_benchmarks"]["sha256"],
                         {"bench0": h01_calibration._sha256(h01_calibration._canonical(heldout["bench0"]))})
        changed = Path(self.tmp.name) / "hashbench_changed"
        (changed / "bench0").mkdir(parents=True)
        (changed / "bench0" / "test.json").write_text(json.dumps([{"instruction": "o2b held-out item two"}]))
        report = h01_calibration.calibration_resource_report(manifest)
        self.assertEqual((report["heldout_benchmarks"]["location_source"], report["heldout_benchmarks"]["identity"]),
                         ("recorded", "sha256"))
        self.assertEqual(h01_calibration.calibration_resource_report(
            manifest, heldout_dataset_dir=str(bench))["heldout_benchmarks"]["location_source"], "explicit")
        with self.assertRaisesRegex(ValueError, "held-out benchmarks differ"):
            h01_calibration.materialize(manifest, "subset_0", heldout_dataset_dir=str(changed))
        with self.assertRaisesRegex(ValueError, "held-out benchmarks differ"):
            h01_calibration.calibration_resource_report(manifest, heldout_dataset_dir=str(changed))
        historical = json.loads(json.dumps(manifest))  # the shape a manifest built before O2b has
        del historical["heldout_benchmarks"]["sha256"]
        self.assertEqual(len(h01_calibration.materialize(historical, "subset_0", heldout_dataset_dir=str(changed))),
                         170)
        historical_report = h01_calibration.calibration_resource_report(historical, heldout_dataset_dir=str(changed))
        self.assertEqual((historical_report["heldout_benchmarks"]["location_source"],
                          historical_report["heldout_benchmarks"]["identity"]), ("explicit", "counts_only"))
        self.assertEqual(historical_report["source"]["identity"], "sha256")

    def test_resources_resolve_explicit_then_recorded_then_foundation_default(self):
        """O2b: a manifest recorded elsewhere materializes here from the explicit argument or from the FD default."""
        bench = Path(self.tmp.name) / "resbench"
        (bench / "bench0").mkdir(parents=True)
        (bench / "bench0" / "test.json").write_text(json.dumps([{"instruction": "o2b held-out item three"}]))
        manifest = h01_calibration.build_manifest(dataset_dir=str(bench))
        recorded = h01_calibration.calibration_resource_report(manifest)
        self.assertEqual({name: row["location_source"] for name, row in recorded.items()},
                         {"source": "recorded", "heldout_benchmarks": "recorded"})
        self.assertEqual(recorded["source"]["location"], manifest["source"]["path"])
        elsewhere = Path(self.tmp.name) / "elsewhere"
        manifest["source"]["path"] = str(elsewhere / "math_17k.json")
        manifest["heldout_benchmarks"]["dataset_dir"] = str(elsewhere / "dataset")
        self.assertFalse(elsewhere.exists())
        records = h01_calibration.materialize(manifest, "subset_0", h01_calibration.DEFAULT_TRAIN_DATA, str(bench))
        self.assertEqual(len(records), 170)
        explicit = h01_calibration.calibration_resource_report(manifest, h01_calibration.DEFAULT_TRAIN_DATA,
                                                              str(bench))
        self.assertEqual({name: row["location_source"] for name, row in explicit.items()},
                         {"source": "explicit", "heldout_benchmarks": "explicit"})
        self.assertEqual(explicit["heldout_benchmarks"]["location"], str(bench))
        fd = Path(self.tmp.name) / "fd"
        fd.mkdir()
        shutil.copy(h01_calibration.DEFAULT_TRAIN_DATA, fd / "math_17k.json")
        shutil.copytree(bench, fd / "dataset")
        with mock.patch.object(h01_calibration, "DEFAULT_TRAIN_DATA", str(fd / "math_17k.json")), \
                mock.patch.object(h01_calibration, "DEFAULT_DATASET_DIR", str(fd / "dataset")):
            report = h01_calibration.calibration_resource_report(manifest)
            self.assertEqual(report["source"], {"location": str(fd / "math_17k.json"),
                                                "location_source": "foundation_default", "identity": "sha256"})
            self.assertEqual(report["heldout_benchmarks"], {"location": str(fd / "dataset"),
                                                            "location_source": "foundation_default",
                                                            "identity": "sha256"})
            self.assertEqual(h01_calibration.materialize(manifest, "subset_0"), records)
            with self.assertRaisesRegex(ValueError, "location does not exist"):
                h01_calibration.materialize(manifest, "subset_0", str(elsewhere / "math_17k.json"))

    def test_a_fallback_location_with_wrong_content_is_refused(self):
        """O2b: resolution decides where to read; identity decides whether what is read is the manifest's resource."""
        bench = Path(self.tmp.name) / "wrongbench"
        (bench / "bench0").mkdir(parents=True)
        (bench / "bench0" / "test.json").write_text(json.dumps([{"instruction": "o2b held-out item four"}]))
        manifest = h01_calibration.build_manifest(dataset_dir=str(bench))
        missing = Path(self.tmp.name) / "missing"
        manifest["source"]["path"] = str(missing / "math_17k.json")
        manifest["heldout_benchmarks"]["dataset_dir"] = str(missing / "dataset")
        fd = Path(self.tmp.name) / "fdwrong"
        fd.mkdir()
        source = json.loads(Path(h01_calibration.DEFAULT_TRAIN_DATA).read_text())
        source[0]["output"] += " tampered"
        (fd / "math_17k.json").write_text(json.dumps(source))
        with mock.patch.object(h01_calibration, "DEFAULT_TRAIN_DATA", str(fd / "math_17k.json")), \
                mock.patch.object(h01_calibration, "DEFAULT_DATASET_DIR", str(bench)):
            for call in (lambda: h01_calibration.materialize(manifest, "subset_0"),
                         lambda: h01_calibration.calibration_resource_report(manifest)):
                with self.assertRaisesRegex(ValueError, "does not match the manifest hash: "
                                                        + re.escape(str(fd / "math_17k.json"))):
                    call()
        wrong = Path(self.tmp.name) / "fdwrongbench"
        (wrong / "bench0").mkdir(parents=True)
        (wrong / "bench0" / "test.json").write_text(json.dumps([{"instruction": "o2b held-out item five"}]))
        with mock.patch.object(h01_calibration, "DEFAULT_DATASET_DIR", str(wrong)):
            with self.assertRaisesRegex(ValueError, "held-out benchmarks differ.*" + re.escape(str(wrong))):
                h01_calibration.materialize(manifest, "subset_0", h01_calibration.DEFAULT_TRAIN_DATA)

    def test_another_declared_split_has_its_own_custody(self):
        """D3: a protocol declaring another split gets a pool that excludes that split, recorded as such."""
        other = h01_calibration.build_manifest(val_set_size=200, val_split_seed=7)
        split = h01_calibration.manifest_split(other)
        self.assertEqual((split["size"], split["split_seed"]), (200, 7))
        self.assertEqual(split, h01_calibration.split_identity(h01_calibration.finetune_validation_indices(
            h01_calibration.DEFAULT_TRAIN_DATA, 200, 7), 200, 7))
        self.assertFalse(set(other["units"]["pool"]) & set(other["validation"]["indices"]))
        h01_calibration.check_manifest(other, split=(200, 7))
        with self.assertRaisesRegex(ValueError, "declared split is 120/42"):
            h01_calibration.check_manifest(other, split=(120, 42))
        self.assertEqual(len(h01_calibration.materialize(other, "subset_0")), 170)
        self.assertNotEqual(split, h01_calibration.manifest_split(self.manifest))


class FiniteDifferenceReference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host = C.build_host()
        cls.batch = C.make_batch(C.RAW_BATCHES[0])
        cls.total = count_labels(cls.batch["labels"])

    def test_native_precision_rmsnorm_patch_is_scoped(self):
        from transformers.models.llama import modeling_llama

        original = modeling_llama.LlamaRMSNorm.forward
        norm = self.host.model.norm
        x = torch.randn(3, C.HIDDEN, dtype=torch.float64)
        with h01_fd.native_precision_rmsnorm():
            got = norm(x)
        self.assertIs(modeling_llama.LlamaRMSNorm.forward, original)
        want = norm.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon))
        torch.testing.assert_close(got, want, rtol=0, atol=1e-15)
        self.assertGreater(float((norm(x) - want).abs().max()), 1e-12)  # transformers' own float32 path

    def test_hook_perturbation_equals_the_ocfda_delta(self):
        attached = C.attach_ocfda(self.host)
        probe = h01_fd.probe_directions({0: [7]}, C.HIDDEN, directions=1)[0]
        row = C.wrappers(attached)[(0, "gate_proj")].graft_support.tolist().index(7)
        eps = 3e-2
        with torch.no_grad():
            w = C.wrappers(attached)
            w[(0, "gate_proj")].graft_delta[row] = eps * probe["u"]["gate_proj"]
            w[(0, "up_proj")].graft_delta[row] = eps * probe["u"]["up_proj"]
            w[(0, "down_proj")].graft_delta[:, row] = eps * probe["u"]["down_proj"]
        with h01_fd.native_precision_rmsnorm():
            via_delta = h01_fd.objective(attached, self.batch, self.total)
            with h01_fd.group_perturbation(self.host, probe, eps):
                via_hooks = h01_fd.objective(self.host, self.batch, self.total)
            unperturbed = h01_fd.objective(self.host, self.batch, self.total)
        self.assertLess(abs(via_delta - via_hooks), 1e-13)
        self.assertGreater(abs(via_hooks - unperturbed), 1e-6)

    def test_float64_objective_matches_the_library_normalization(self):
        with h01_fd.native_precision_rmsnorm():
            f64 = h01_fd.objective(self.host, self.batch, self.total, chunk_rows=3)
            lib = h01_fd.objective(self.host, self.batch, self.total, mode="library")
            ref = C.objective64(self.host, [self.batch], self.total).item()
        self.assertLess(abs(f64 - ref), 1e-13)
        self.assertLess(abs(f64 - lib), 1e-6)  # the library loss upcasts logits to float32

    def test_objective_over_micro_batches_is_the_scorers(self):
        batches = [C.make_batch(rows) for rows in C.RAW_BATCHES]
        total = sum(count_labels(b["labels"]) for b in batches)
        with h01_fd.native_precision_rmsnorm():
            whole = h01_fd.objective(self.host, batches, total)
            first = h01_fd.objective(self.host, batches[:1], total)
            ref = C.objective64(self.host, batches, total).item()
            result = score_batches(self.host, batches, dtype=torch.float64, retain_channels={1: [4]}, **SHAPE)
            probe = h01_fd.probe_directions({1: [4]}, C.HIDDEN, directions=1)[0]
            fd = h01_fd.finite_differences(self.host, batches, [probe], (1e-4, 5e-5), mode="float64")[0]
        self.assertLess(abs(whole - ref), 1e-13)
        self.assertGreater(abs(whole - first), 1e-3)  # both micro-batches count, under one global denominator
        ug = h01_fd.directional_derivative(result.retained, probe)
        self.assertLess(abs(fd[5e-5] - ug) / abs(ug), 1e-6)

    def test_fp64_finite_differences_validate_the_scorer(self):
        with h01_fd.native_precision_rmsnorm():
            result = score_batches(self.host, [self.batch], dtype=torch.float64,
                                   retain_channels=lambda s: h01_fd.probe_channels(s, (1, 12, 24)), **SHAPE)
            probes = h01_fd.probe_directions(h01_fd.probe_channels(result.scores, (1, 12, 24)), C.HIDDEN)
            ug = [h01_fd.directional_derivative(result.retained, p) for p in probes]
            eps = (1e-4, 5e-5, 2.5e-5)
            report = h01_fd.evaluate(ug, h01_fd.finite_differences(self.host, self.batch, probes, eps, mode="float64"),
                                     eps)
        summary = report["summary"]
        print(f"\n[fd64] {summary}")
        self.assertEqual(summary["n"], 12)
        self.assertTrue(summary["passed"])
        self.assertLess(summary["median_rel_err"], 1e-6)

    def test_evaluate_applies_the_section_5_4_tolerances(self):
        good = h01_fd.evaluate([1.0, -2.0], [{1e-2: 1.001, 5e-3: 1.0005}, {1e-2: -2.0, 5e-3: -2.0}], (1e-2, 5e-3))
        bad = h01_fd.evaluate([1.0, -2.0], [{1e-2: 1.1, 5e-3: 1.1}, {1e-2: -2.0, 5e-3: -2.0}], (1e-2, 5e-3))
        flip = h01_fd.evaluate([1.0, -2.0], [{1e-2: 1.0, 5e-3: 1.0}, {1e-2: 2.0, 5e-3: 2.0}], (1e-2, 5e-3))
        outlier = h01_fd.evaluate([1.0, 1.0, 1.0], [{1e-2: 1.0, 5e-3: 1.0}, {1e-2: 1.0, 5e-3: 1.0},
                                                    {1e-2: 1.06, 5e-3: 1.06}], (1e-2, 5e-3))
        self.assertTrue(good["summary"]["passed"])
        self.assertFalse(bad["summary"]["passed"])
        self.assertEqual(outlier["summary"]["median_rel_err"], 0.0)
        self.assertFalse(outlier["summary"]["passed"])  # one probe beyond the 5e-2 maximum fails the reference
        self.assertFalse(flip["summary"]["passed"])

    def test_fp64_memory_estimate_for_llama_3_2_1b(self):
        config = LlamaConfig(vocab_size=128256, hidden_size=2048, intermediate_size=8192, num_hidden_layers=16,
                             num_attention_heads=32, num_key_value_heads=8, tie_word_embeddings=True)
        est = h01_fd.memory_estimate(config, batch_size=8, seq_len=256, chunk_rows=512)
        self.assertEqual(est["num_params"], 1_235_814_400)
        self.assertAlmostEqual(est["weights_gib"], 1_235_814_400 * 8 / 2**30)
        self.assertLess(est["total_gib"], 14.0)


from tests.test_h01_tokenization import SNAPSHOT  # noqa: E402


@unittest.skipUnless(SNAPSHOT is not None, "Llama-3.2-1B tokenizer not in local HF cache")
class ScoringCliCustody(unittest.TestCase):
    """h01_score end to end on a tiny saved Llama: calibration-unit custody, selection, retention, arm provenance."""

    @classmethod
    def setUpClass(cls):
        from transformers import AutoTokenizer, LlamaForCausalLM

        from fine_tuning.selection import h01_score

        cls.h01_score = h01_score
        cls.tmp = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.tmp.name)
        tok = AutoTokenizer.from_pretrained(str(SNAPSHOT), local_files_only=True)
        torch.manual_seed(0)
        config = LlamaConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=64, num_hidden_layers=2,
                             num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
        LlamaForCausalLM(config).save_pretrained(root / "model")
        tok.save_pretrained(root / "model")
        cls.calibration = h01_calibration.build_manifest()
        h01_calibration.write_manifest(root / "calibration.json", cls.calibration)
        cls.shape = dict(num_layers=2, hidden_size=16, intermediate_size=64, k=5)
        cls.random_manifest = h01_arms.write_random_support(root / "random", 7001, **cls.shape)
        cls.top = cls._score("top")
        cls.bottom = cls._score("bottom")

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    @classmethod
    def _score(cls, selection):
        out = cls.root / f"score_{selection}"
        argv = ["h01_score", "--model", str(cls.root / "model"), "--calibration-manifest",
                str(cls.root / "calibration.json"), "--unit", "ncurve_n25_d0", "--output-dir", str(out), "--k", "5",
                "--device", "cpu", "--selection", selection, "--retain-support", str(cls.root / "random" / "support.json")]
        state = (torch.are_deterministic_algorithms_enabled(), torch.backends.cuda.matmul.allow_tf32,
                 torch.backends.cudnn.allow_tf32)
        try:  # h01_score sets process-wide determinism for its own process; keep it out of the other tests
            with mock.patch.object(sys, "argv", argv), mock.patch("builtins.print"):
                cls.h01_score.main()
        finally:
            torch.use_deterministic_algorithms(state[0])
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = state[1], state[2]
        return out

    def test_manifest_records_the_calibration_unit(self):
        manifest = json.loads((self.top / "manifest.json").read_text())
        cal = manifest["metadata"]["calibration"]
        self.assertEqual(cal["unit"], "ncurve_n25_d0")
        self.assertEqual(cal["unit_sha256"], self.calibration["unit_sha256"]["ncurve_n25_d0"])
        self.assertEqual(cal["manifest_sha256"], h01_calibration.manifest_sha256(self.calibration))
        self.assertEqual(cal["items"], self.calibration["units"]["ncurve_n25_d0"])
        self.assertEqual(manifest["metadata"]["calibration_items"], 25)
        self.assertEqual(manifest["metadata"]["retained_supports"], [self.random_manifest["support_sha256"]])
        self.assertEqual(manifest["retained_sha256"], h01_gate0._sha(self.top / "retained.pt"))

    def test_selection_and_retention(self):
        scores = torch.load(self.top / "scores.pt")
        top, bottom = read_support(self.top / "support.json"), read_support(self.bottom / "support.json")
        shape = dict(num_layers=2, hidden_size=16, intermediate_size=64)
        self.assertEqual(top, select_supports(scores, k=5, **shape))
        self.assertEqual(bottom, select_supports(-torch.load(self.bottom / "scores.pt"), k=5, **shape))
        self.assertTrue(torch.equal(scores, torch.load(self.bottom / "scores.pt")))  # same unit, same scores
        retained = torch.load(self.top / "retained.pt")
        random_support = read_support(self.root / "random" / "support.json")
        for layer in range(2):
            want = set(top["supports"][str(layer)]["gate_proj"]) | set(random_support["supports"][str(layer)]["gate_proj"])
            self.assertEqual(set(retained[layer]["channels"]), want)

    def test_scored_supports_carry_arm_provenance(self):
        for arm, out in (("importance", self.top), ("low", self.bottom)):
            payload, record = h01_arms.load_support_with_provenance(arm, out / "support.json", out / "manifest.json")
            self.assertEqual(record["calibration"]["unit"], "ncurve_n25_d0")
            # with its calibration manifest the record is custody-verified and complete for train() (D1, D3)
            _, verified = h01_arms.load_support_with_provenance(arm, out / "support.json", out / "manifest.json",
                                                                self.root / "calibration.json")
            self.assertEqual(verified["calibration"]["validation"], h01_calibration.manifest_split(self.calibration))
            self.assertEqual(verified["calibration"]["unit"], "ncurve_n25_d0")
            h01_arms.check_record(arm, verified)
            with self.assertRaisesRegex(ValueError, "complete support provenance"):
                h01_arms.check_record(arm, record)
        with self.assertRaisesRegex(ValueError, "selection"):
            h01_arms.load_support_with_provenance("low", self.top / "support.json", self.top / "manifest.json")


class Gate0PlanAndMetrics(unittest.TestCase):
    def test_plan_order_and_retention(self):
        steps = h01_gate0.plan("/r", python="py")
        names = [s["name"] for s in steps]
        self.assertEqual(len(steps), 1 + 6 + 2 + 6 + 1 + 25 + 3)
        self.assertEqual(names[:9], ["calibration"] + [f"random_{s}" for s in range(7001, 7007)]
                         + ["score_pool_run1", "score_pool_run2"])
        self.assertLess(names.index("score_subset_5"), names.index("score_diagnostic"))
        self.assertEqual(names[-3:], ["fd_fp32", "fd_fp64", "fd_bf16"])
        diag = steps[names.index("score_diagnostic")]["cmd"]
        self.assertEqual(diag.count("--retain-support"), 12)
        self.assertIn("/r/random/seed_7003/support.json", steps[names.index("score_subset_2")]["cmd"])

    def test_plan_is_not_executed_without_the_flag(self):
        with mock.patch.object(h01_gate0, "execute") as run, mock.patch.object(sys, "argv", ["g", "--output-root",
                                                                                             "/r"]), \
                mock.patch("builtins.print"):
            h01_gate0.main()
        run.assert_not_called()

    def _tree(self, root: Path):
        gen = torch.Generator().manual_seed(0)
        shape = dict(SHAPE, k=C.K)
        randoms = {}
        for seed in h01_gate0.RANDOM_SEEDS:
            h01_arms.write_random_support(root / "random" / f"seed_{seed}", seed, **shape)
            randoms[seed] = read_support(root / "random" / f"seed_{seed}" / "support.json")
        names = ["pool_run1", "pool_run2", "diagnostic"] + [f"subset_{k}" for k in range(6)] + [
            f"ncurve_n{n}_d{d}" for n in (25, 50, 100, 200, 400) for d in range(5)]
        supports = {}
        for name in names:
            d = root / "score" / name
            d.mkdir(parents=True)
            scores = torch.rand(C.LAYERS, C.INTERMEDIATE, generator=gen) + 0.01
            torch.save(scores, d / "scores.pt")
            supports[name] = select_supports(scores, k=C.K, **SHAPE)
            write_support(d / "support.json", supports[name])
        shutil.copy(root / "score" / "pool_run1" / "scores.pt", root / "score" / "pool_run2" / "scores.pt")

        def retained(payloads):
            out = {}
            for layer in range(C.LAYERS):
                ch = sorted({c for p in payloads for c in p["supports"][str(layer)]["gate_proj"]})
                out[layer] = {"channels": ch, "gate_proj": torch.randn(len(ch), C.HIDDEN, generator=gen),
                              "up_proj": torch.randn(len(ch), C.HIDDEN, generator=gen),
                              "down_proj": torch.randn(C.HIDDEN, len(ch), generator=gen)}
            return out

        for k, seed in enumerate(h01_gate0.RANDOM_SEEDS):
            torch.save(retained([supports[f"subset_{k}"], randoms[seed]]), root / "score" / f"subset_{k}" / "retained.pt")
        torch.save(retained([supports[f"subset_{k}"] for k in range(6)] + list(randoms.values())),
                   root / "score" / "diagnostic" / "retained.pt")
        (root / "fd").mkdir()
        (root / "fd" / "fd_fp64.json").write_text(json.dumps({"fp64_fd": {"summary": {"passed": True}}}))
        (root / "fd" / "fd_bf16.json").write_text(json.dumps({"bf16_scorer_bitwise_deterministic": True,
                                                               "bf16_sign_gate_passed": True}))
        return supports

    def test_metrics_and_verdict(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            supports = self._tree(root)
            result = h01_gate0.metrics(root)
            self.assertTrue(result["gate0_passed"], result["gate0_checks"])
            self.assertEqual(len(result["stability"]["pairwise_jaccard"]), 15)
            d = torch.load(root / "score" / "diagnostic" / "retained.pt")
            k0 = torch.load(root / "score" / "subset_0" / "retained.pt")
            dot = 0.0
            for layer in range(C.LAYERS):
                for c in supports["subset_0"]["supports"][str(layer)]["gate_proj"]:
                    i, j = d[layer]["channels"].index(c), k0[layer]["channels"].index(c)
                    dot += float((d[layer]["gate_proj"][i] * k0[layer]["gate_proj"][j]).sum()
                                 + (d[layer]["up_proj"][i] * k0[layer]["up_proj"][j]).sum()
                                 + (d[layer]["down_proj"][:, i] * k0[layer]["down_proj"][:, j]).sum())
            row = result["crosshalf"][0]["importance"]
            self.assertAlmostEqual(row["dot"], dot, places=4)
            self.assertAlmostEqual(row["delta_L_D"], -5e-4 * dot, places=7)
            torch.save(torch.load(root / "score" / "pool_run1" / "scores.pt") * (1 + 1e-7),
                       root / "score" / "pool_run2" / "scores.pt")
            self.assertFalse(h01_gate0.metrics(root)["gate0_checks"]["deterministic"])


if __name__ == "__main__":
    unittest.main()