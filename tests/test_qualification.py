"""PROTOCOL: G-SELECT checkpoint provenance and qualification, separate from reading (owner D2, 2026-12-04)."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

from fine_tuning.graft.support_format import read_support, support_sha256
from fine_tuning.selection import qualification as A
from fine_tuning.selection import arms, calibration as cal
from fine_tuning.selection.calibration import split_identity
from fine_tuning.selection.importance_scorer import select_supports, write_scoring_artifacts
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
    """Metadata as train() now writes it: base fields plus finetune._gselect_metadata."""
    if arm == "random":
        record = {"arm": "random", "support_sha256": "a" * 64, "support_manifest_sha256": "b" * 64, "seed": 7001,
                  "support_manifest_format": "h01-random-support-manifest-v1"}
    else:
        record = {"arm": arm, "support_sha256": "a" * 64, "support_manifest_sha256": "b" * 64,
                  "support_manifest_format": "h01-score-manifest-v1", "scores_sha256": "c" * 64,
                  "scores_verified": True, "custody_verified": True,
                  "calibration": {"manifest_sha256": "m" * 64, "unit": unit, "unit_sha256": "u" * 64,
                                  "source_sha256": "s" * 64, "validation": custody_split}}
    return dict(base(arm), **finetune._gselect_metadata(arm, record, DETERMINISM, split, declared))


def historical():
    """The shape _validate_gselect_metadata admits today (tests/test_train_support_paths): no split, seed, custody or TF32 record."""
    return dict(base("importance"), gselect_arm="importance", determinism={"deterministic_algorithms": True},
                support_provenance={"arm": "importance", "support_sha256": "a" * 64})


class Separation(unittest.TestCase):
    def test_historical_metadata_stays_readable_and_is_not_qualified_by_assumption(self):
        old = historical()
        checkpoints._validate_gselect_metadata(old)  # reading: unchanged, still admitted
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
    def test_random_arm_qualifies_under_the_gselect_contract(self):
        self.assertEqual(A.qualify(new_checkpoint("random"))["verdict"], "qualified")

    def test_scored_arms_need_the_contract_to_declare_admissible_units(self):
        meta = new_checkpoint(unit="pool")
        verdict = A.qualify(meta)
        self.assertEqual((verdict["verdict"], verdict["not_declared"]), ("insufficient_evidence", ["admissible_units"]))
        self.assertEqual(A.qualify(meta, dict(A.GSELECT_CONTRACT, admissible_units=["pool"]))["verdict"], "qualified")
        self.assertEqual(A.qualify(meta, dict(A.GSELECT_CONTRACT, admissible_units=["subset_0"]))["verdict"],
                         "not_qualified")
        sub = new_checkpoint(unit="subset_3")
        self.assertEqual(A.qualify(sub, dict(A.GSELECT_CONTRACT, admissible_units=["subset_3"]))["verdict"], "qualified")

    def test_the_split_is_judged_against_the_declared_contract_and_against_custody(self):
        other = split_identity(range(200), 200, 7)
        meta = new_checkpoint("random", split=other)
        self.assertEqual(A.qualify(meta)["verdict"], "not_qualified")  # G-SELECT declares 120/42
        self.assertEqual(A.qualify(meta, dict(A.GSELECT_CONTRACT, validation_split=(200, 7)))["verdict"], "qualified")
        broken = new_checkpoint(split=SPLIT, custody_split=other)
        units = dict(A.GSELECT_CONTRACT, admissible_units=["subset_0"])
        fields = [m["field"] for m in A.qualify(broken, units)["mismatched"]]
        self.assertEqual(fields, ["validation_split"])

    def test_execution_settings_and_k_are_contract_criteria(self):
        units = dict(A.GSELECT_CONTRACT, admissible_units=["subset_0"])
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


SHAPE = dict(num_layers=1, hidden_size=8, intermediate_size=64)  # k=57 of 64: the G-SELECT contract's k, cheap to build
K = 57


def random_metadata(root):
    """Metadata train() writes for a random run whose support is the file ``root`` holds (no model, no GPU)."""

    arms.write_random_support(root, 7001, **SHAPE, k=K)
    payload = read_support(root / "support.json")
    manifest = json.loads((root / "manifest.json").read_text())
    record = arms.support_provenance("random", payload, manifest)
    metadata = dict(base("random"), ocfda_k=K, support_sha256=record["support_sha256"],
                    **finetune._gselect_metadata("random", record, DETERMINISM, SPLIT, None))
    return metadata, {"support_json": str(root / "support.json"), "support_manifest": str(root / "manifest.json")}


def calibration_manifest():
    """A structurally valid calibration manifest with invented items, so no dataset is read (read_manifest checks it)."""

    pool = list(range(2000, 2000 + cal.POOL_SIZE))
    units = {"pool": pool}
    for index in range(cal.SUBSETS):
        units[f"subset_{index}"] = pool[index * cal.SUBSET_SIZE:(index + 1) * cal.SUBSET_SIZE]
    start = cal.SUBSETS * cal.SUBSET_SIZE
    units["diagnostic"] = pool[start:start + cal.DIAGNOSTIC_SIZE]
    units["reserve"] = pool[start + cal.DIAGNOSTIC_SIZE:]
    units["fd_probe"] = units["diagnostic"][:cal.FD_PROBE_SIZE]
    for size in cal.NCURVE_SIZES:
        for draw in range(cal.NCURVE_DRAWS):
            units[f"ncurve_n{size}_d{draw}"] = pool[:size]
    items = {str(index): hashlib.sha256(f"item-{index}".encode()).hexdigest() for index in pool}
    indices = list(range(cal.VAL_SET_SIZE))  # the split SPLIT names, and no pool item: check_manifest requires that
    return {"format": cal.CALIBRATION_FORMAT, "source": {"path": "/not/read", "sha256": "1" * 64, "records": 20000},
            "validation": dict(split_identity(indices, cal.VAL_SET_SIZE, cal.VAL_SPLIT_SEED), indices=indices),
            "units": units, "items": items,
            "unit_sha256": {name: cal.unit_sha256(ids, items) for name, ids in units.items()}}


def scored_metadata(root, unit="subset_0"):
    """An importance run's metadata, built by the file path train_arm uses, and the files behind it."""

    root.mkdir(parents=True, exist_ok=True)
    manifest = calibration_manifest()
    calibration = root / "calibration.json"
    digest = cal.write_manifest(calibration, manifest)
    scores = torch.arange(SHAPE["num_layers"] * SHAPE["intermediate_size"], dtype=torch.float32).reshape(
        SHAPE["num_layers"], SHAPE["intermediate_size"]) % 7
    scored = {"selection": "top", "calibration": {"manifest_sha256": digest, "unit": unit,
                                                 "unit_sha256": manifest["unit_sha256"][unit]}}
    out = root / "scored"
    write_scoring_artifacts(out, scores, select_supports(scores, k=K, **SHAPE), metadata=scored)
    _, record = arms.load_support_with_provenance("importance", out / "support.json", out / "manifest.json",
                                                      calibration, split=(cal.VAL_SET_SIZE, cal.VAL_SPLIT_SEED))
    metadata = dict(base("importance"), ocfda_k=K, support_sha256=record["support_sha256"],
                    **finetune._gselect_metadata("importance", record, DETERMINISM, record["calibration"]["validation"],
                                             None))
    return metadata, record, {"support_json": str(out / "support.json"),
                              "support_manifest": str(out / "manifest.json"), "scores": str(out / "scores.pt"),
                              "calibration_manifest": str(calibration)}


def checkpoint_files(root, aligned=True):
    """The support buffers a checkpoint stores (graft_artifact), padded to k indices, and its directory."""

    tensors = {}
    for projection in ("gate_proj", "up_proj", "down_proj"):
        indices = range(K) if aligned or projection != "down_proj" else range(1, K + 1)
        tensors[f"model.layers.0.mlp.{projection}.graft_support"] = torch.tensor(list(indices), dtype=torch.int64)
    root.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(root / "model.safetensors"))
    return {"checkpoint_dir": str(root)}


class EvidenceFromFiles(unittest.TestCase):
    """O2a: qualification tells a claim the metadata makes from a check a file settles, and never from a missing one."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_without_files_every_field_is_declared_or_missing_and_the_verdict_is_unchanged(self):
        metadata, files = random_metadata(self.root)
        declared_only = A.qualify(metadata)
        checked = A.qualify(metadata, files=files)
        self.assertEqual(declared_only["verdict"], checked["verdict"])  # files add evidence, not verdicts
        self.assertEqual(declared_only["verdict"], "qualified")
        self.assertEqual(list(declared_only["evidence"]), list(A.required_fields("random")))
        self.assertEqual({s for s in declared_only["evidence"].values()}, {"declared"})
        self.assertEqual(declared_only["files"], {})
        for field in ("support_sha256", "ocfda_k", "geometry", "support_provenance.arm",
                      "support_provenance.support_sha256", "support_provenance.support_manifest_sha256",
                      "support_provenance.seed"):
            self.assertEqual((declared_only["evidence"][field], checked["evidence"][field]), ("declared", "verified"),
                             field)
        for field in ("protocol", "method", "training_seed", "bf16", "determinism.cuda_matmul_tf32",
                      "admissible_calibration_units", "validation_split.indices_sha256"):
            self.assertEqual(checked["evidence"][field], "declared", field)  # nothing in a file records it
        self.assertEqual(checked["missing"], [])
        self.assertEqual(checked["mismatched"], [])

    def test_a_field_the_files_do_not_carry_stays_missing(self):
        metadata, files = random_metadata(self.root)
        del metadata["support_provenance"]["seed"]
        verdict = A.qualify(metadata, dict(A.GSELECT_CONTRACT, require_verified=("support_provenance.seed",)), files=files)
        self.assertEqual(verdict["evidence"]["support_provenance.seed"], "missing")
        self.assertIn("support_provenance.seed", verdict["missing"])
        self.assertEqual(verdict["unverified"], ["support_provenance.seed"])
        self.assertEqual(verdict["verdict"], "insufficient_evidence")

    def test_a_file_that_disagrees_is_a_mismatch_and_not_a_verification(self):
        metadata, files = random_metadata(self.root)
        metadata["support_sha256"] = "a" * 64  # the claim, while the support file hashes to something else
        verdict = A.qualify(metadata, dict(A.GSELECT_CONTRACT, require_verified=("support_sha256",)), files=files)
        self.assertEqual(verdict["evidence"]["support_sha256"], "declared")
        self.assertEqual(verdict["unverified"], ["support_sha256"])
        self.assertIn("support_sha256", [m["field"] for m in verdict["mismatched"]])
        self.assertIn(support_sha256(read_support(self.root / "support.json")),
                      [m["file"] for m in verdict["mismatched"] if m["field"] == "support_sha256"])
        self.assertEqual(verdict["verdict"], "not_qualified")  # a mismatch outranks a merely unverified field

    def test_require_verified_with_declared_only_evidence_is_insufficient_evidence(self):
        metadata, files = random_metadata(self.root)
        contract = dict(A.GSELECT_CONTRACT, require_verified=("support_provenance.support_manifest_sha256",))
        declared = A.qualify(metadata, contract)
        self.assertEqual(declared["verdict"], "insufficient_evidence")
        self.assertNotEqual(declared["verdict"], "qualified")
        self.assertEqual(declared["unverified"], ["support_provenance.support_manifest_sha256"])
        self.assertEqual(declared["evidence"]["support_provenance.support_manifest_sha256"], "declared")
        verified = A.qualify(metadata, contract, files=files)
        self.assertEqual((verified["verdict"], verified["unverified"]), ("qualified", []))

    def test_the_calibration_manifest_settles_the_scored_record(self):
        metadata, record, files = scored_metadata(self.root)
        contract = dict(A.GSELECT_CONTRACT, admissible_units=["subset_0"])
        verdict = A.qualify(metadata, contract, files=files)
        self.assertEqual(verdict["mismatched"], [])
        self.assertEqual(verdict["verdict"], "qualified")
        for field in A.SCORED + ("validation_split.size", "validation_split.indices_sha256"):
            self.assertEqual(verdict["evidence"][field], "verified", field)
        self.assertEqual(verdict["evidence"]["admissible_calibration_units"], "declared")
        tampered = dict(metadata, support_provenance=dict(record, calibration=dict(record["calibration"],
                                                                                  manifest_sha256="0" * 64)))
        broken = A.qualify(tampered, contract, files=files)
        self.assertEqual(broken["verdict"], "not_qualified")
        self.assertIn("support_provenance.calibration.manifest_sha256", [m["field"] for m in broken["mismatched"]])
        self.assertEqual(broken["evidence"]["support_provenance.calibration.manifest_sha256"], "declared")
        self.assertEqual(broken["evidence"]["support_provenance.custody_verified"], "declared")

    def test_the_checkpoint_s_own_support_buffers_settle_k_and_geometry(self):
        metadata, _files = random_metadata(self.root)
        aligned = checkpoint_files(self.root / "ckpt")
        verdict = A.qualify(metadata, files=aligned)
        self.assertEqual((verdict["evidence"]["ocfda_k"], verdict["evidence"]["geometry"]), ("verified", "verified"))
        self.assertEqual(verdict["verdict"], "qualified")
        spread = checkpoint_files(self.root / "spread", aligned=False)
        mismatch = A.qualify(metadata, files=spread)
        self.assertEqual(mismatch["verdict"], "not_qualified")
        self.assertEqual([m["field"] for m in mismatch["mismatched"]], ["geometry"])
        self.assertEqual(mismatch["evidence"]["geometry"], "declared")

    def test_files_must_name_known_existing_files(self):
        metadata, _files = random_metadata(self.root)
        with self.assertRaisesRegex(ValueError, "unknown files entries"):
            A.qualify(metadata, files={"calibration": "/tmp/whatever.json"})
        with self.assertRaises(FileNotFoundError):
            A.qualify(metadata, files={"support_json": str(self.root / "absent.json")})

    def test_qualification_instantiates_no_model_or_tokenizer(self):
        import transformers

        metadata, files = random_metadata(self.root)
        scored, _record, scored_files = scored_metadata(self.root / "scored_run")
        contract = dict(A.GSELECT_CONTRACT, admissible_units=["subset_0"])
        with mock.patch.object(transformers.AutoTokenizer, "from_pretrained",
                               side_effect=AssertionError("no tokenizer")), \
                mock.patch.object(transformers.AutoModelForCausalLM, "from_pretrained",
                                  side_effect=AssertionError("no model")):
            random_verdict = A.qualify(metadata, files=dict(files, **checkpoint_files(self.root / "ckpt_model")))
            scored_verdict = A.qualify(scored, contract, files=scored_files)
        self.assertEqual(random_verdict["verdict"], "qualified")
        self.assertEqual(random_verdict["evidence"]["support_provenance.seed"], "verified")
        self.assertEqual(scored_verdict["evidence"]["support_provenance.scores_verified"], "verified")

    def test_cli_checks_the_files_it_is_given_and_prints_the_evidence(self):
        metadata, files = random_metadata(self.root)
        Path(self.root, A.METADATA_NAME).write_text(json.dumps(metadata))
        out = io.StringIO()
        with redirect_stdout(out):
            A.main([str(self.root), "--support-json", files["support_json"],
                    "--support-manifest", files["support_manifest"]])
        printed = json.loads(out.getvalue())
        self.assertEqual(printed["evidence"]["support_provenance.support_manifest_sha256"], "verified")
        self.assertEqual(printed["verdict"], "qualified")


if __name__ == "__main__":
    unittest.main()


def test_checkpoint_evidence_reads_a_checkpoint_saved_by_graft_artifact(tmp_path):
    """The checkpoint check against the real legacy layout ``train()`` writes, not hand-named tensors."""

    from transformers import LlamaConfig, LlamaForCausalLM

    from fine_tuning.graft.graft_artifact import save_graft
    from fine_tuning.graft.ocfda import get_ocfda_model

    config = LlamaConfig(hidden_size=8, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=2, vocab_size=32, max_position_embeddings=16)
    torch.manual_seed(0)
    model = get_ocfda_model(LlamaForCausalLM(config), geometry="aligned", support_seed=3, k=5)
    save_graft(model, str(tmp_path), legacy_checkpoint=True)
    found = A._from_checkpoint({"checkpoint_dir": str(tmp_path)}, {})
    assert found == {"ocfda_k": 5, "geometry": "aligned"}
    supports = A._checkpoint_supports(str(tmp_path))
    assert sorted(supports) == ["0", "1"] and all(len(p) == 3 for p in supports.values())


def test_an_environment_error_is_not_read_as_a_verdict(tmp_path):
    files = checkpoint_files(tmp_path / "ckpt")
    metadata = dict(base("random"), ocfda_k=K)
    with mock.patch.object(A, "_checkpoint_supports", side_effect=ImportError("safetensors missing")):
        try:
            A.qualify(metadata, files=files)
        except ImportError:
            pass
        else:
            raise AssertionError("an error that is not a file disagreement must propagate, not become a mismatch")
