"""G-SELECT finite-difference reference (Revision 4, section 5) with a genuine FP64 objective.

The 2026-11-24 real-scale check showed that a float32 forward puts a ~1e-5 noise floor under the directional derivative,
so the section 5.4 tolerances cannot be met with an FP32 replica. This module keeps the section 5.3 probe design and
the section 5.4 tolerances unchanged and evaluates the objective in float64:

* the model is loaded in float64; LlamaRMSNorm (which upcasts to float32 for any input dtype) runs in the input dtype
  inside ``native_precision_rmsnorm``; the RoPE tables are computed by transformers in float32 then cast, a fixed
  constant of the function rather than perturbation-dependent rounding;
* the cross-entropy is summed in float64 over the shifted L-intended labels, chunked over rows, and divided by the
  same unshifted count the scorer passes as ``num_items_in_batch``;
* the perturbation is the section 5.1 output-hook intervention, exactly ``Delta theta_{l,j} = eps * u`` (no OCFDA
  wrapper, no host weight modified), so the reference is independent of the OCFDA implementation.

The analytic side is the FP32 replica scorer's signed group gradient (``score_batches(..., retain_channels=...)``) on
the same probe batch. Phases: ``fp32`` (scores + retained probe gradients), ``fp64`` (finite differences, tolerances),
``bf16`` (production noise, section 5.5: reported, plus the sign-agreement and determinism checks).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch
import torch.nn.functional as F

from ..protocol.h01_objective import count_labels
from ..graft.h01_support import PROJECTIONS

PROBE_RANKS = (1, 2048, 4096, 8192)  # 1-based ranks within each layer (descending score, lowest-index tie-break)
DIRECTIONS = 2
DIRECTION_SEED = 20261203
FP64_EPS = (1e-2, 5e-3, 2.5e-3)  # the section 5.3 FP32-path grid, now evaluated with the FP64 objective
BF16_EPS = (2e-1, 1e-1)
TOLERANCES = {"median_rel_err": 1e-2, "max_rel_err": 5e-2, "convergence": 5e-2, "sign_agreement": 0.95,
              "finite": 1.0}  # section 5.4, unchanged
BF16_SIGN_AGREEMENT = 0.90  # section 5.5
GIB = 2**30


def probe_channels(scores: torch.Tensor, ranks: Iterable[int] = PROBE_RANKS) -> dict[int, list[int]]:
    out = {}
    for layer in range(scores.shape[0]):
        order = sorted(range(scores.shape[1]), key=lambda c: (-float(scores[layer, c]), c))
        out[layer] = [order[r - 1] for r in ranks if r <= len(order)]
    return out


def probe_directions(channels: Mapping[int, Iterable[int]], hidden_size: int, directions: int = DIRECTIONS,
                     seed: int = DIRECTION_SEED) -> list[dict[str, Any]]:
    """Fixed random unit directions over each channel's 3 x hidden group (gate row, up row, down column)."""

    gen = torch.Generator().manual_seed(seed)
    probes = []
    for layer in sorted(channels):
        for channel in channels[layer]:
            for d in range(directions):
                u = torch.randn(3, hidden_size, generator=gen, dtype=torch.float64)
                u = u / u.norm()
                probes.append({"layer": int(layer), "channel": int(channel), "direction": d,
                               "u": {"gate_proj": u[0], "up_proj": u[1], "down_proj": u[2]}})
    return probes


def directional_derivative(retained: Mapping[int, Mapping[str, Any]], probe: Mapping[str, Any]) -> float:
    entry = retained[probe["layer"]]
    row = entry["channels"].index(probe["channel"])
    g = {"gate_proj": entry["gate_proj"][row], "up_proj": entry["up_proj"][row], "down_proj": entry["down_proj"][:, row]}
    return float(sum((g[p].double() * probe["u"][p]).sum() for p in PROJECTIONS))


@contextlib.contextmanager
def native_precision_rmsnorm():
    """LlamaRMSNorm in the input's dtype (transformers upcasts to float32 even for float64 inputs)."""

    from transformers.models.llama import modeling_llama

    original = modeling_llama.LlamaRMSNorm.forward

    def forward(self, hidden_states):
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))

    modeling_llama.LlamaRMSNorm.forward = forward
    try:
        yield
    finally:
        modeling_llama.LlamaRMSNorm.forward = original


@contextlib.contextmanager
def group_perturbation(model: Any, probe: Mapping[str, Any], eps: float):
    """Section 5.1: gate[..., j] += eps x.u_gate; up[..., j] += eps x.u_up; down += eps u_down y[..., j]."""

    mlp = model.model.layers[probe["layer"]].mlp
    j = probe["channel"]

    def row_hook(projection):
        def hook(module, inputs, output):
            u = probe["u"][projection].to(device=output.device, dtype=output.dtype)
            output = output.clone()
            output[..., j] += eps * (inputs[0] @ u)
            return output
        return hook

    def down_hook(module, inputs, output):
        u = probe["u"]["down_proj"].to(device=output.device, dtype=output.dtype)
        return output + eps * inputs[0][..., j:j + 1] * u

    handles = [mlp.gate_proj.register_forward_hook(row_hook("gate_proj")),
               mlp.up_proj.register_forward_hook(row_hook("up_proj")),
               mlp.down_proj.register_forward_hook(down_hook)]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def _as_batches(batches: Any) -> list:
    return [batches] if isinstance(batches, Mapping) else list(batches)


@torch.no_grad()
def objective(model: Any, batches: Any, total: int, *, mode: str = "float64", chunk_rows: int = 512) -> float:
    """The scorer's objective over the same micro-batches: sum of CE over shifted labels / ``total``.

    ``float64``: chunked float64 cross-entropy. ``library``: the model's own loss (production) per micro-batch with
    ``num_items_in_batch=total``, summed exactly as the scorer accumulates it."""

    if mode not in ("float64", "library"):
        raise ValueError(f"mode must be 'float64' or 'library', got {mode!r}")
    device = next(model.parameters()).device
    if mode == "library":
        value = 0.0
        for batch in _as_batches(batches):
            ids, mask, labels = (batch[k].to(device) for k in ("input_ids", "attention_mask", "labels"))
            value += float(model(input_ids=ids, attention_mask=mask, labels=labels, num_items_in_batch=total).loss)
        return value
    weight = model.lm_head.weight.to(torch.float64)
    total_ce = torch.zeros((), dtype=torch.float64, device=device)
    for batch in _as_batches(batches):
        ids, mask, labels = (batch[k].to(device) for k in ("input_ids", "attention_mask", "labels"))
        hidden = model.model(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state[:, :-1]
        target = labels[:, 1:]
        valid = target != -100
        hidden, target = hidden[valid], target[valid]
        for start in range(0, hidden.shape[0], chunk_rows):
            logits = hidden[start:start + chunk_rows].to(torch.float64) @ weight.T
            total_ce += F.cross_entropy(logits, target[start:start + chunk_rows], reduction="sum")
    return float(total_ce) / total


def finite_differences(model: Any, batches: Any, probes: list, eps_grid: Iterable[float], *,
                       mode: str, chunk_rows: int = 512, log=None) -> list[dict[float, float]]:
    batch = _as_batches(batches)
    total = sum(count_labels(b["labels"]) for b in batch)
    out = []
    for i, probe in enumerate(probes):
        d = {}
        for eps in eps_grid:
            values = []
            for sign in (1.0, -1.0):
                with group_perturbation(model, probe, sign * eps):
                    values.append(objective(model, batch, total, mode=mode, chunk_rows=chunk_rows))
            d[eps] = (values[0] - values[1]) / (2 * eps)
        out.append(d)
        if log:
            log(f"fd probe {i + 1}/{len(probes)} layer {probe['layer']} channel {probe['channel']} {d}")
    return out


def evaluate(ug: list[float], fd: list[Mapping[float, float]], eps_grid: tuple[float, ...]) -> dict[str, Any]:
    """Section 5.4: best eps minimizes |D(eps) - D(eps/2)| over the halving pairs; relative error at the best eps."""

    pairs = list(zip(eps_grid, eps_grid[1:]))
    rows = []
    for u, d in zip(ug, fd):
        finite = all(map(lambda v: v == v and abs(v) != float("inf"), list(d.values()) + [u]))
        best = min(pairs, key=lambda e: abs(d[e[0]] - d[e[1]])) if len(pairs) else (eps_grid[0], eps_grid[0])
        rows.append({"u_dot_g": u, "fd": {str(e): v for e, v in d.items()}, "best_eps": best[0], "finite": finite,
                     "rel_err": abs(d[best[0]] - u) / max(abs(u), 1e-8),
                     "convergence": abs(d[best[0]] - d[best[1]]) / max(abs(d[best[0]]), 1e-8),
                     "sign_agree": (d[best[0]] > 0) == (u > 0)})
    errs = sorted(r["rel_err"] for r in rows)
    summary = {"n": len(rows), "median_rel_err": statistics.median(errs), "max_rel_err": errs[-1],
               "max_convergence": max(r["convergence"] for r in rows),
               "sign_agreement": sum(r["sign_agree"] for r in rows) / len(rows),
               "finite": sum(r["finite"] for r in rows) / len(rows),
               "best_eps_counts": {str(e): sum(r["best_eps"] == e for r in rows) for e in eps_grid}}
    summary["passed"] = (summary["median_rel_err"] <= TOLERANCES["median_rel_err"]
                         and summary["max_rel_err"] <= TOLERANCES["max_rel_err"]
                         and summary["max_convergence"] <= TOLERANCES["convergence"]
                         and summary["sign_agreement"] >= TOLERANCES["sign_agreement"]
                         and summary["finite"] >= TOLERANCES["finite"])
    return {"probes": rows, "summary": summary, "tolerances": TOLERANCES}


def memory_estimate(config: Any, *, batch_size: int, seq_len: int, dtype_bytes: int = 8, chunk_rows: int = 512,
                    num_params: int | None = None) -> dict[str, float]:
    """Upper-bound GiB for one no-grad FP64 objective evaluation (weights + the largest live activations).

    Decoder layer: residual/normed hidden (x4), q/k/v/o, the SDPA math-backend score and probability matrices,
    gate/up/act outputs; head: one logits chunk and its log-softmax. Parameters counted once (tied embeddings)."""

    h, i, v = config.hidden_size, config.intermediate_size, config.vocab_size
    heads, layers = config.num_attention_heads, config.num_hidden_layers
    kv = getattr(config, "num_key_value_heads", heads)
    if num_params is None:
        head_dim = h // heads
        per_layer = h * (heads * head_dim) * 2 + h * (kv * head_dim) * 2 + 3 * h * i + 2 * h
        num_params = v * h * (1 if getattr(config, "tie_word_embeddings", False) else 2) + layers * per_layer + h
    tokens = batch_size * seq_len
    layer_act = tokens * (4 * h + 4 * h + 3 * i) + 2 * batch_size * heads * seq_len * seq_len
    head_act = 2 * min(chunk_rows, tokens) * v + 2 * tokens * h
    out = {"weights_gib": num_params * dtype_bytes / GIB, "layer_activations_gib": layer_act * dtype_bytes / GIB,
           "head_activations_gib": head_act * dtype_bytes / GIB, "num_params": num_params}
    out["total_gib"] = out["weights_gib"] + out["layer_activations_gib"] + out["head_activations_gib"]
    return out


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="G-SELECT FP64 finite-difference reference (GPU; Gate 0).")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--calibration-manifest", required=True)
    parser.add_argument("--unit", default="fd_probe")
    parser.add_argument("--phase", choices=("fp32", "fp64", "bf16", "estimate"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-rows", type=int, default=512)
    parser.add_argument("--micro-batch", type=int, default=4,
                        help="items per scorer/objective micro-batch; 4 keeps the FP32 replica scorer within 16 GiB")
    parser.add_argument("--max-probes", type=int, default=0, help="debug only: limit the probe count")
    args = parser.parse_args()

    import os

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq

    from .calibration import manifest_sha256, materialize, read_manifest
    from ..protocol.h01_objective import LIntendedCollator, encode_calibration_examples
    from .importance_scorer import score_batches
    from ..foundation.hosts import TRUST_REMOTE_CODE

    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rev = {"revision": args.revision} if args.revision else {}
    manifest = read_manifest(args.calibration_manifest)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=TRUST_REMOTE_CODE, local_files_only=True, **rev)
    tok.pad_token_id, tok.padding_side = 0, "left"
    examples = materialize(manifest, args.unit)
    coll = LIntendedCollator(DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8, return_tensors="pt", padding=True))
    encoded = encode_calibration_examples(tok, examples, max_length=256)
    batch = [coll(encoded[i:i + args.micro_batch]) for i in range(0, len(encoded), args.micro_batch)]
    custody = {"calibration_manifest_sha256": manifest_sha256(manifest), "unit": args.unit,
               "unit_sha256": manifest["unit_sha256"][args.unit],
               "micro_batch_shapes": [list(b["input_ids"].shape) for b in batch],
               "total_tokens": sum(count_labels(b["labels"]) for b in batch)}
    largest = max(batch, key=lambda b: b["input_ids"].numel())["input_ids"].shape
    config = AutoConfig.from_pretrained(args.model, trust_remote_code=TRUST_REMOTE_CODE, local_files_only=True, **rev)
    shape = dict(num_layers=config.num_hidden_layers, hidden_size=config.hidden_size,
                 intermediate_size=config.intermediate_size)

    def load(dtype):
        model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, attn_implementation="sdpa",
                                                     trust_remote_code=TRUST_REMOTE_CODE, local_files_only=True, **rev).to(args.device).eval()
        for p in model.parameters():
            p.requires_grad_(False)
        return model

    def peak():
        return torch.cuda.max_memory_allocated() / GIB if torch.cuda.is_available() else None

    report: dict[str, Any] = {"phase": args.phase, "custody": custody}
    if args.phase == "estimate":
        report["fp64_memory_estimate"] = memory_estimate(config, batch_size=largest[0], seq_len=largest[1],
                                                         chunk_rows=args.chunk_rows)
    elif args.phase in ("fp32", "bf16"):
        dtype = torch.float32 if args.phase == "fp32" else torch.bfloat16
        model = load(dtype)
        if args.phase == "fp32":
            result = score_batches(model, batch, device=args.device, retain_channels=probe_channels, **shape)
        else:
            channels = {int(k): v for k, v in json.loads((out_dir / "probes.json").read_text())["channels"].items()}
            result = score_batches(model, batch, device=args.device, retain_channels=channels, **shape)
            again = score_batches(model, batch, device=args.device, retain_channels=channels, **shape)
            report["bf16_scorer_bitwise_deterministic"] = bool(torch.equal(result.scores, again.scores))
        tag = args.phase
        torch.save(result.scores, out_dir / f"scores_{tag}.pt")
        torch.save(result.retained, out_dir / f"retained_{tag}.pt")
        report["hashes"] = {f"scores_{tag}.pt": _sha(out_dir / f"scores_{tag}.pt"),
                            f"retained_{tag}.pt": _sha(out_dir / f"retained_{tag}.pt")}
        if args.phase == "fp32":
            channels = probe_channels(result.scores)
            (out_dir / "probes.json").write_text(json.dumps(
                {"channels": channels, "ranks": PROBE_RANKS, "directions": DIRECTIONS, "seed": DIRECTION_SEED},
                indent=1, sort_keys=True) + "\n")
        else:
            fp32 = torch.load(out_dir / "scores_fp32.pt")
            retained32 = torch.load(out_dir / "retained_fp32.pt")
            probes = probe_directions(channels, shape["hidden_size"])[: args.max_probes or None]
            ug32 = [directional_derivative(retained32, p) for p in probes]
            ug16 = [directional_derivative(result.retained, p) for p in probes]
            report["bf16_vs_fp32_sign_agreement"] = sum((a > 0) == (b > 0) for a, b in zip(ug16, ug32)) / len(probes)
            report["bf16_sign_gate_passed"] = report["bf16_vs_fp32_sign_agreement"] >= BF16_SIGN_AGREEMENT
            fd16 = finite_differences(model, batch, probes, BF16_EPS, mode="library", chunk_rows=args.chunk_rows)
            rel = sorted(abs(d[BF16_EPS[0]] - u) / max(abs(u), 1e-8) for d, u in zip(fd16, ug32))
            report["bf16_fd_vs_fp32_autodiff"] = {"median_rel": statistics.median(rel),
                                                  "p90_rel": rel[int(0.9 * (len(rel) - 1))]}
            per_layer = []
            for layer in range(shape["num_layers"]):
                a, b = fp32[layer].double(), result.scores[layer].double()
                ra, rb = a.argsort().argsort().double(), b.argsort().argsort().double()
                spearman = float(torch.corrcoef(torch.stack([ra, rb]))[0, 1])
                top = lambda s: set(sorted(range(s.shape[0]), key=lambda c: (-float(s[c]), c))[:57])  # noqa: E731
                per_layer.append({"layer": layer, "spearman": spearman, "top57_overlap": len(top(a) & top(b))})
            report["fp32_vs_bf16_scores"] = per_layer
        report["peak_gib"] = peak()
    else:  # fp64
        retained32 = torch.load(out_dir / "retained_fp32.pt")
        channels = {int(k): v for k, v in json.loads((out_dir / "probes.json").read_text())["channels"].items()}
        probes = probe_directions(channels, shape["hidden_size"])[: args.max_probes or None]
        ug = [directional_derivative(retained32, p) for p in probes]
        report["fp64_memory_estimate"] = memory_estimate(config, batch_size=largest[0], seq_len=largest[1],
                                                         chunk_rows=args.chunk_rows)
        with native_precision_rmsnorm():
            model = load(torch.float64)
            fd = finite_differences(model, batch, probes, FP64_EPS, mode="float64", chunk_rows=args.chunk_rows,
                                    log=lambda m: print(m, flush=True))
        report["fp64_fd"] = evaluate(ug, fd, FP64_EPS)
        for row, probe in zip(report["fp64_fd"]["probes"], probes):
            row.update(layer=probe["layer"], channel=probe["channel"], direction=probe["direction"])
        report["peak_gib"] = peak()
    path = out_dir / f"fd_{args.phase}.json"
    path.write_text(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("fp64_fd", "fp32_vs_bf16_scores")}, indent=1,
                     default=str))
    if args.phase == "fp64":
        print(json.dumps(report["fp64_fd"]["summary"], indent=1))


if __name__ == "__main__":
    main()
