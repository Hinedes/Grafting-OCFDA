"""CPU tests for validate_cohort's explicit precondition and validation-result errors.

Each test drives one `if ...: raise` check to its error by calling the smallest function that contains it with
crafted inputs. The two checks reachable without patching anything live in `cohort()`; the `main()` checks need
the GPU endpoint, so `load_checkpoint`, `GPerfDecoder`, `run_chunk`, `logits_of`, `step_digests`, `journal_hook`
and the evaluator process scope are patched. `main()` also leaves process-global torch state behind, so each test
restores it in teardown.

`validate_cohort` is imported by a fixture, not at module scope: importing it loads transformers' lazy submodules,
and once `gperf.segmented` has loaded, `sys.modules["transformers"]` is a different object from the one
`gperf.compat` imported. A collection-time import would therefore break the version check in
tests/test_gperf_cpu.py::test_compat_reports_reasons_outside_the_envelope for the rest of the session.
"""

import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

CHUNK = [("AddSub", 0, "### Instruction:\nq0\n\n### Response:\n0", "0")]
FROZEN = [{"key": "AddSub:0", "task": "AddSub", "pred": "0", "correct": True}]


@pytest.fixture
def vc():
    from fine_tuning.gperf import validate_cohort

    return validate_cohort


@pytest.fixture(autouse=True)
def restore_torch_state():
    before = (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
              torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])
        torch.backends.cuda.matmul.allow_tf32 = before[2]
        torch.backends.cudnn.allow_tf32 = before[3]


# ---------------------------------------------------------------- input preconditions inside cohort()

def write_dataset(root: Path, counts: dict) -> Path:
    for task, count in counts.items():
        (root / task).mkdir(parents=True)
        rows = [{"instruction": f"q{i}", "input": "", "answer": str(i)} for i in range(count)]
        (root / task / "test.json").write_text(json.dumps(rows))
    return root


def manifest_of(vc, dataset: Path, counts: dict) -> dict:
    return {
        "files": {str(dataset / task / "test.json"): vc.sha256_file(dataset / task / "test.json") for task in counts},
        "record_counts": dict(counts),
    }


def test_cohort_rejects_dataset_hash_mismatch(vc, tmp_path):
    counts = {task: 20 for task in vc.TASKS}
    dataset = write_dataset(tmp_path / "dataset", counts)
    manifest = manifest_of(vc, dataset, counts)
    manifest["files"][str(dataset / "AddSub" / "test.json")] = "0" * 64
    with pytest.raises(ValueError, match="dataset file hash does not match the artifact manifest: AddSub"):
        vc.cohort(dataset, manifest)


def test_cohort_rejects_record_count_mismatch(vc, tmp_path):
    counts = {task: 20 for task in vc.TASKS}
    dataset = write_dataset(tmp_path / "dataset", counts)
    manifest = manifest_of(vc, dataset, counts)
    manifest["record_counts"]["AddSub"] = 21
    with pytest.raises(ValueError, match="record count does not match the artifact manifest: AddSub"):
        vc.cohort(dataset, manifest)


def test_cohort_rejects_wrong_cohort_size(vc, tmp_path):
    counts = {task: 20 for task in vc.TASKS}
    dataset = write_dataset(tmp_path / "dataset", counts)
    manifest = manifest_of(vc, dataset, counts)
    with patch.object(vc, "SIZE", sum(counts.values()) + 1):
        with pytest.raises(ValueError, match="cohort size is 120, expected 121"):
            vc.cohort(dataset, manifest)


# ---------------------------------------------------------------- checks inside main()

class Handle:
    def remove(self):
        pass


class Model:
    """Only the attributes main() touches on the loaded checkpoint before it can reach a result check."""

    device = "cpu"

    def __init__(self):
        self.config = type("Config", (), {"vocab_size": 4})()

    def eval(self):
        return self

    def register_forward_hook(self, hook):
        return Handle()


class Tokenizer:
    padding_side = "right"

    def __call__(self, prompts, **kwargs):
        return type("Batch", (), {"to": lambda self, device: self})()


class Decoder:
    def __init__(self, model, check=True, strict=True):
        self.check = check
        self.last_run = {"path": "gperf", "accounting_ok": True, "iterations": 1}
        self.stats = {}
        self.captures = {}

    def generate(self, *args, **kwargs):
        return type("Out", (), {"sequences": torch.zeros(1, 1, dtype=torch.long)})()


def frozen_sha() -> str:
    return hashlib.sha256(json.dumps([CHUNK]).encode()).hexdigest()


def prepare(tmp_path: Path) -> tuple[dict, Path]:
    """The endpoint, prior and argv a failing main() needs; the weights exist so a correct sha can be given."""
    endpoint = tmp_path / "endpoint"
    endpoint.mkdir()
    (endpoint / "model.safetensors").write_bytes(b"weights")
    (endpoint / "artifact_manifest.json").write_text(json.dumps({"heldout_dataset": {"files": {}, "record_counts": {}}}))
    prior = tmp_path / "prior"
    (prior / "results" / "eval120").mkdir(parents=True)
    (prior / "results" / "eval120" / "sdpa.jsonl").write_text(json.dumps({"items": FROZEN}) + "\n")
    args = {"endpoint": endpoint, "prior": prior}
    return args, endpoint


def write_spec(prior: Path, endpoint: Path, endpoint_sha: str, prompt_sha: str) -> None:
    (prior / "results" / "eval120" / "eval.json").write_text(json.dumps({
        "plan": {"endpoint": str(endpoint.resolve()), "endpoint_sha256": endpoint_sha, "seed": 0},
        "ordered_prompts_sha256": prompt_sha,
    }))


def argv_of(tmp_path: Path, args: dict) -> list[str]:
    return ["validate_cohort", "--endpoint", str(args["endpoint"]), "--dataset", str(tmp_path / "dataset"),
            "--prior", str(args["prior"]), "--out", str(tmp_path / "out.json"), "--part", "exact"]


def test_main_rejects_endpoint_spec_mismatch(vc, tmp_path):
    args, endpoint = prepare(tmp_path)
    write_spec(args["prior"], endpoint, endpoint_sha="0" * 64, prompt_sha=frozen_sha())
    with patch.object(sys, "argv", argv_of(tmp_path, args)):
        with pytest.raises(ValueError, match="endpoint path or weights hash does not match the frozen eval plan"):
            vc.main()


def test_main_rejects_ordered_prompt_hash_mismatch(vc, tmp_path):
    args, endpoint = prepare(tmp_path)
    write_spec(args["prior"], endpoint, endpoint_sha=vc.sha256_file(endpoint / "model.safetensors"),
               prompt_sha="1" * 64)
    with patch.object(vc, "cohort", return_value=[CHUNK]), patch.object(sys, "argv", argv_of(tmp_path, args)):
        with pytest.raises(ValueError, match="rebuilt cohort ordered-prompt hash does not match the frozen eval spec"):
            vc.main()


def run_exact(vc, tmp_path, ref_items, decoder, **patched):
    """main(--part exact) with the checkpoint, decoder, chunk runner and process scope patched out."""
    args, endpoint = prepare(tmp_path)
    write_spec(args["prior"], endpoint, endpoint_sha=vc.sha256_file(endpoint / "model.safetensors"),
               prompt_sha=frozen_sha())
    context = [patch.object(vc, "cohort", return_value=[CHUNK]),
               patch.object(vc, "load_checkpoint", return_value=(Model(), Tokenizer(), None)),
               patch.object(vc, "GPerfDecoder", lambda *a, **k: decoder),
               patch.object(vc, "run_chunk", return_value=(ref_items, 0.0, None)),
               patch.object(vc.process, "evaluator_process", nullcontext),
               patch.object(sys, "argv", argv_of(tmp_path, args))]
    context += [patch.object(vc, name, value) for name, value in patched.items()]
    for ctx in context:
        ctx.start()
    try:
        vc.main()
    finally:
        for ctx in reversed(context):
            ctx.stop()


def test_main_rejects_reference_items_that_differ_from_frozen(vc, tmp_path):
    with pytest.raises(RuntimeError, match="reference vs frozen"):
        run_exact(vc, tmp_path, [{"key": "other"}], Decoder(None))


def test_main_rejects_failed_exactness_check(vc, tmp_path):
    decoder = Decoder(None)
    decoder.last_run = {"path": "gperf", "accounting_ok": False, "iterations": 1}
    with pytest.raises(RuntimeError) as raised:
        run_exact(vc, tmp_path, FROZEN, decoder,
                  logits_of=lambda *a, **k: ([torch.zeros(1)], None),
                  step_digests=lambda *a, **k: ([torch.zeros(1)], Handle()),
                  journal_hook=lambda store: (lambda base: (store.append("journal"), base)[1]))
    chunk, label, ok, run = raised.value.args[0]
    assert (chunk, label) == (0, "check")
    assert ok["accounting"] is False
    assert run["accounting_ok"] is False
    # journal_bits is the other False: run_chunk is patched, so the G-PERF side records no journal entry
    assert [name for name, passed in ok.items() if not passed] == ["accounting", "journal_bits"]
