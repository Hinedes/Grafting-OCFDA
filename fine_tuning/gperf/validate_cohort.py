"""Full-cohort exactness and timing validation of the opt-in G-PERF backend from the integrated code.

Rebuilds the frozen 120-prompt cohort (8 chunks of the six benchmarks, beam 4, 256 new tokens) and checks its
ordered-prompt hash against the frozen evaluation spec, then:
  --part exact : per chunk, the reference path (unmodified _run_generation, default process settings) and the
                 G-PERF backend (inside evaluator_process, strict accounting) in check mode, after 0xA5 and after
                 0x5A allocator poisoning; items vs the frozen eval and vs the reference (incl. returned_ids),
                 iterations, beam journals as raw bits, a raw-bit digest of the full-vocabulary logits of EVERY
                 forward of the full generation, and the full logits tensors of prefill + 4 cached steps compared
                 element by element as raw bits.
  --part timing: G-PERF cohort wall, one warm-up pass then --repeats passes, timed as the frozen evaluator timed
                 a chunk (tokenize -> generate -> parse items), every run checked against the frozen items.
Usage (an isolated evaluator process):
  python -m fine_tuning.gperf.validate_cohort --endpoint DIR --dataset DIR --prior DIR --out FILE --part exact
"""

import argparse
import hashlib
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch
from transformers.generation import utils as generation_utils
from transformers.generation.beam_search import BeamSearchScorer

from fine_tuning.foundation.artifacts import sha256_file
from fine_tuning.train.checkpoints import load_checkpoint
from fine_tuning.evaluation.evaluate import _response_from_decoded, _run_generation, generate_prompt, load_data, score_prediction
from fine_tuning.gperf import process
from fine_tuning.gperf.backend import GPerfDecoder
from fine_tuning.gperf.state import bits

TASKS = ("AddSub", "MultiArith", "SingleEq", "gsm8k", "AQuA", "SVAMP")
BEAMS, MAX_NEW, BATCH, SIZE = 4, 256, 16, 120


def cohort(dataset, manifest):
    """The frozen cohort order (identical construction to the G-PERF evaluator's batches(dataset, 120, ...))."""
    hashes = {Path(k).parent.name: v for k, v in manifest["files"].items()}
    items = []
    for task in TASKS:
        if not sha256_file(dataset / task / "test.json") == hashes[task]:
            raise ValueError(f"dataset file hash does not match the artifact manifest: {task}")
        rows = load_data(task, dataset_dir=str(dataset))
        if not len(rows) == manifest["record_counts"][task]:
            raise ValueError(f"record count does not match the artifact manifest: {task}")
        items.extend((task, i, generate_prompt(rows[i]["instruction"], rows[i].get("input")), rows[i]["answer"])
                     for i in (round(i * (len(rows) - 1) / 19) for i in range(20)))
    if not len(items) == SIZE:
        raise ValueError(f"cohort size is {len(items)}, expected {SIZE}")
    return [items[i: i + BATCH] for i in range(0, len(items), BATCH)]


def journal_hook(store):
    def hook(base):
        class Journal(base):
            def process(self, input_ids, next_scores, next_tokens, next_indices, **kw):
                out = super().process(input_ids, next_scores, next_tokens, next_indices, **kw)
                store.append([bits(next_scores).cpu().tolist(), next_tokens.cpu().tolist(), next_indices.cpu().tolist(),
                              {k: bits(v).cpu().tolist() for k, v in out.items() if v is not None}])  # raw bits
                return out
        return Journal
    return hook


def run_chunk(model, tokenizer, chunk, generate):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    encoded = tokenizer([it[2] for it in chunk], padding=True, return_tensors="pt").to(model.device)
    out = generate(encoded)
    torch.cuda.synchronize()
    prompt_length = encoded["input_ids"].size(1)
    rows = []
    for tokens, (task, index, _, gold) in zip(out.sequences.cpu().tolist(), chunk, strict=True):
        response = _response_from_decoded(tokenizer.decode(tokens, skip_special_tokens=True))
        pred, flag = score_prediction(task, response, gold)
        ids = tokens[prompt_length:]
        rows.append({"key": f"{task}:{index}", "task": task, "pred": pred, "correct": bool(flag),
                     "response": response, "tokens": [v for v in ids if v != tokenizer.pad_token_id],
                     "returned_ids": ids})
    return rows, time.perf_counter() - t0, encoded


def strip(items):
    return [{k: v for k, v in x.items() if k != "returned_ids"} for x in items]


def poison(byte):
    torch.cuda.synchronize()
    held = []
    for size, n in ((256 * 1024, 800), (2 * 2**20, 200), (16 * 2**20, 60), (128 * 2**20, 8)):
        for _ in range(n):
            t = torch.empty(size, dtype=torch.uint8, device="cuda")
            t.fill_(byte)
            held.append(t)
    torch.cuda.synchronize()
    del held


def step_digests(model, weights):
    """Forward hook recording an exact linear digest (mod 2^64) of every forward's logits bits."""
    store = []

    def hook(_m, _a, o):
        x = bits(o.logits).reshape(-1).to(torch.int64)
        store.append(torch.stack([(x * w[: x.numel()]).sum() for w in weights]))
    return store, model.register_forward_hook(hook)


def logits_of(model, generate):
    seen = []
    h = model.register_forward_hook(lambda m, a, o: seen.append(o.logits.detach().clone()))
    try:
        seq = generate().sequences
    finally:
        h.remove()
    return seen, seq


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "dataset", "prior", "out"):
        p.add_argument(f"--{name}", type=Path, required=True)
    p.add_argument("--part", choices=("exact", "timing"), required=True)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    spec = json.loads((args.prior / "results/eval120/eval.json").read_text())
    plan = spec["plan"]
    endpoint = args.endpoint.resolve()
    if not (str(endpoint) == plan["endpoint"]
            and sha256_file(endpoint / "model.safetensors") == plan["endpoint_sha256"]):
        raise ValueError(f"endpoint path or weights hash does not match the frozen eval plan: {endpoint}")
    manifest = json.loads((endpoint / "artifact_manifest.json").read_text())
    chunks = cohort(args.dataset, manifest["heldout_dataset"])
    if not hashlib.sha256(json.dumps(chunks).encode()).hexdigest() == spec["ordered_prompts_sha256"]:
        raise ValueError("rebuilt cohort ordered-prompt hash does not match the frozen eval spec")
    frozen = [json.loads(s)["items"] for s in (args.prior / "results/eval120/sdpa.jsonl").read_text().splitlines()]
    torch.manual_seed(plan["seed"])
    model, tokenizer, _ = load_checkpoint(str(endpoint), dtype="bf16", device_map="auto")
    model.eval()
    tokenizer.padding_side = "left"
    R = {"part": args.part, "ordered_prompts_sha256": spec["ordered_prompts_sha256"], "chunks": {}}

    if args.part == "exact":
        dec = GPerfDecoder(model, check=True, strict=True)
        g = torch.Generator(device="cpu").manual_seed(12)
        weights = [torch.randint(1, 2**62, (4 * BATCH * model.config.vocab_size,), generator=g,
                                 dtype=torch.int64).to(model.device) for _ in range(2)]
        with process.evaluator_process():  # capture both banks first, so every digested forward is a measured one
            for ci in (0, len(chunks) - 1):
                warm = tokenizer([it[2] for it in chunks[ci]], padding=True, return_tensors="pt").to(model.device)
                dec.generate(warm, tokenizer, BEAMS, 2, _run_generation)
        for i, chunk in enumerate(chunks):
            jr = []
            dr, h = step_digests(model, weights)
            try:
                with patch.object(generation_utils, "BeamSearchScorer", journal_hook(jr)(BeamSearchScorer)):
                    ref, _, enc = run_chunk(model, tokenizer, chunk,
                                            lambda e: _run_generation(model, e, tokenizer, BEAMS, MAX_NEW))
            finally:
                h.remove()
            if not strip(ref) == frozen[i]:
                raise RuntimeError(("reference vs frozen", i))
            lr = logits_of(model, lambda: _run_generation(model, enc, tokenizer, BEAMS, 5))
            rec = {"prompts": len(chunk), "iterations": len(jr)}
            with process.evaluator_process():
                for label, pb in (("check", None), ("poisonA5", 0xA5), ("poison5A", 0x5A)):
                    dec.check = label == "check"
                    if pb is not None:
                        poison(pb)
                    jg = []
                    dg, h = step_digests(model, weights)
                    try:
                        got, _, _ = run_chunk(model, tokenizer, chunk, lambda e: dec.generate(
                            e, tokenizer, BEAMS, MAX_NEW, _run_generation, scorer_hook=journal_hook(jg)))
                    finally:
                        h.remove()
                    run = dec.last_run
                    ok = {"path_gperf": run["path"] == "gperf", "accounting": run["accounting_ok"],
                          "items_frozen": strip(got) == frozen[i], "items_eq_reference": got == ref,
                          "iterations": run["iterations"] == len(jr), "journal_bits": jg == jr,
                          "logits_bits_every_step": len(dg) == len(dr) == len(jr)
                          and torch.equal(torch.stack(dg), torch.stack(dr))}
                    rec[label] = ok
                    if not all(ok.values()):
                        raise RuntimeError((i, label, ok, run))
                lg = logits_of(model, lambda: dec.generate(enc, tokenizer, BEAMS, 5, _run_generation))
            n = [int((bits(a) != bits(b)).sum()) for a, b in zip(lr[0], lg[0], strict=True)]  # raw bits
            rec["logits"] = {"n_differ": n, "steps": len(lg[0]), "elements_per_step": lr[0][0].numel(),
                             "sequences_equal": bool(torch.equal(lr[1], lg[1]))}
            if not (sum(n) == 0 and len(lg[0]) == 5 and rec["logits"]["sequences_equal"]):
                raise RuntimeError((i, n))
            R["chunks"][i] = rec
            print("chunk", i, "prompts", rec["prompts"], "iterations", rec["iterations"], "exact", flush=True)
        R["total_prompts"] = sum(c["prompts"] for c in R["chunks"].values())
        R["total_iterations"] = sum(c["iterations"] for c in R["chunks"].values())
        R["all_exact"] = True
        R["decoder_stats"] = dict(dec.stats)
    else:
        dec = GPerfDecoder(model, strict=True)
        with process.evaluator_process():
            gen = lambda e: dec.generate(e, tokenizer, BEAMS, MAX_NEW, _run_generation)  # noqa: E731
            for i, chunk in enumerate(chunks):  # warm-up (captures both banks)
                got, _, _ = run_chunk(model, tokenizer, chunk, gen)
                if not strip(got) == frozen[i]:
                    raise RuntimeError(("timing warm-up vs frozen", i))
            walls = []
            for rep in range(args.repeats):
                total = 0.0
                for i, chunk in enumerate(chunks):
                    got, seconds, _ = run_chunk(model, tokenizer, chunk, gen)
                    if not (strip(got) == frozen[i] and dec.last_run["path"] == "gperf"
                            and dec.last_run["accounting_ok"]):
                        raise RuntimeError(("timed run vs frozen", i))
                    R["chunks"].setdefault(i, []).append(seconds)
                    total += seconds
                walls.append(total)
                print("rep", rep, round(total, 3), flush=True)
        R["cohort_wall_s"] = walls
        R["decoder_stats"] = dict(dec.stats)
        R["captures"] = {str(k): v for k, v in dec.captures.items()}
    args.out.write_text(json.dumps(R, indent=1, default=str) + "\n")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
