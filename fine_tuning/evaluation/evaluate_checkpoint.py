"""Evaluate a saved Super-Tuning checkpoint on arithmetic benchmarks."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import json
import os

from ..protocol.b1_constants import B1_PROTOCOL
from ..train.checkpoints import load_checkpoint
from .evaluate import eval_model

BENCHMARKS = ("AddSub", "MultiArith", "SingleEq", "gsm8k", "AQuA", "SVAMP")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--base_model", default="", help="Override the base model saved in checkpoint metadata.")
    parser.add_argument("--datasets", default=",".join(BENCHMARKS))
    parser.add_argument(
        "--dataset_dir",
        default="",
        help="Directory containing <dataset>/test.json files; defaults to the packaged benchmark snapshots.",
    )
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    parser.add_argument("--max_examples", type=int, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=4)
    parser.add_argument("--generation_batch_size", type=int, default=1)
    parser.add_argument(
        "--decode_backend",
        choices=["auto", "reference", "gperf"],
        default="auto",
        help="'auto' (default) uses the G-PERF backend for batched generation (--generation_batch_size > 1) on a "
        "supported environment and the unmodified reference path otherwise (unbatched runs, sealed B1 checkpoints, "
        "CUBLAS_WORKSPACE_CONFIG unset, no CUDA/Triton, changed HF sources); G-PERF itself takes the reference path "
        "for any request outside its envelope. 'reference' is the unmodified comparison oracle and opt-out; 'gperf' "
        "forces the backend for batched generation. With G-PERF this process enables deterministic algorithms, 1 CPU "
        "intra-op thread and fill_uninitialized_memory=False for its duration.",
    )
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument(
        "--resume_progress",
        action="store_true",
        help="Explicitly resume existing evaluation progress instead of requiring fresh progress files.",
    )
    parser.add_argument("--no_resume_progress", action="store_true", help="Do not resume generic checkpoint progress.")
    parser.add_argument("--no_merge_rosa", dest="merge_rosa", action="store_false")
    parser.set_defaults(merge_rosa=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or os.path.join(args.checkpoint, "evaluation")
    os.makedirs(output_dir, exist_ok=True)
    model, tokenizer, metadata = load_checkpoint(
        args.checkpoint,
        base_model=args.base_model or None,
        dtype=args.dtype,
        merge_rosa=args.merge_rosa,
    )
    manifest_dataset_dir = (
        metadata.get("dataset_artifacts", {}).get("heldout_dataset", {}).get("path")
        if metadata.get("protocol") == B1_PROTOCOL
        else None
    )
    if metadata.get("protocol") == B1_PROTOCOL and args.dataset_dir:
        if os.path.abspath(args.dataset_dir) != os.path.abspath(manifest_dataset_dir or ""):
            raise RuntimeError("B1 checkpoints must be evaluated on their manifest-held-out benchmark subsets")
    dataset_dir = args.dataset_dir or manifest_dataset_dir or None
    resume_progress = args.resume_progress or (
        metadata.get("protocol") != B1_PROTOCOL and not args.no_resume_progress
    )

    scores = {}
    requested = args.decode_backend
    args.decode_backend, auto_reason = resolve_decode_backend(requested, metadata, args.generation_batch_size)
    if auto_reason:
        print(f"decode backend: {requested} -> reference ({auto_reason})")
    if args.decode_backend == "gperf":
        from ..gperf.process import evaluator_process

        backend_scope = evaluator_process(dedicated=True)  # deterministic, TF32 off; all restored on any exit
    else:
        backend_scope = nullcontext()
    with backend_scope:
        _evaluate_all(args, model, tokenizer, output_dir, dataset_dir, resume_progress, scores)
    scores["Average"] = sum(scores.values()) / len(scores)

    result = {"checkpoint": args.checkpoint, "metadata": metadata, "accuracy": scores}
    if args.decode_backend == "gperf":  # a reference-path run (explicit or resolved by auto) writes unchanged output
        from ..gperf.backend import decoder_for

        result["decode_backend"] = args.decode_backend
        result["decode_backend_selection"] = {"requested": requested, "resolved": "gperf"}
        result["gperf_stats"] = dict(decoder_for(model).stats)
    result_path = os.path.join(output_dir, "accuracy.json")
    with open(result_path, "w", encoding="utf-8") as result_file:
        json.dump(result, result_file, indent=2, sort_keys=True)
    print(json.dumps(scores, indent=2, sort_keys=True))
    print("Wrote", result_path)


def resolve_decode_backend(requested: str, metadata: dict, generation_batch_size: int):
    """(backend, reason): 'auto' becomes 'gperf' only where the backend can apply at all; otherwise 'reference'
    and the reason. Unbatched generation never reaches the backend (eval_model calls the reference path), so an
    explicit 'gperf' resolves to reference too, before any evaluator scope opens; other explicit choices are returned
    unchanged."""
    if requested == "gperf" and generation_batch_size <= 1:
        return "reference", "unbatched"
    if requested != "auto":
        return requested, None
    if metadata.get("protocol") == B1_PROTOCOL:
        return "reference", "sealed_b1_protocol"
    if generation_batch_size <= 1:
        return "reference", "unbatched"
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        return "reference", "cublas_workspace_config_unset"  # deterministic cuBLAS (G-PERF's setting) requires it
    from ..gperf.compat import environment_reason

    reason = environment_reason()
    return ("reference", reason) if reason else ("gperf", None)


def _evaluate_all(args, model, tokenizer, output_dir, dataset_dir, resume_progress, scores) -> None:
    for dataset in (item.strip() for item in args.datasets.split(",") if item.strip()):
        progress_path = os.path.join(output_dir, f"{dataset}.jsonl")
        if not resume_progress and os.path.exists(progress_path) and os.path.getsize(progress_path) > 0:
            raise RuntimeError(f"Evaluation progress already exists; use a fresh output directory: {progress_path}")
        scores[dataset] = 100.0 * eval_model(
            dataset,
            model,
            tokenizer,
            dataset_dir=dataset_dir,
            max_examples=args.max_examples,
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            verbose=args.verbose,
            progress_path=progress_path,
            resume_progress=resume_progress,
            generation_batch_size=args.generation_batch_size,
            decode_backend=args.decode_backend,
        )


if __name__ == "__main__":
    main()
