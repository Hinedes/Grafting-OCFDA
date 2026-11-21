#!/usr/bin/env python3
"""H01 importance-scoring CLI.

Scores a calibration pool with the frozen host model, selects 57 aligned
channels per layer, and writes scores, support, and a hashed manifest.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq

try:
    from .h01_objective import LIntendedCollator, encode_calibration_examples
    from .h01_scorer import score_batches, select_supports, write_scoring_artifacts
    from .h01_support import assert_support_matches_model
except ImportError:  # pragma: no cover - standalone execution
    from h01_objective import LIntendedCollator, encode_calibration_examples
    from h01_scorer import score_batches, select_supports, write_scoring_artifacts
    from h01_support import assert_support_matches_model


def load_examples(path: str) -> list[dict]:
    source = Path(path)
    if source.suffix == ".jsonl":
        return [json.loads(line) for line in source.read_text().splitlines() if line.strip()]
    data = json.loads(source.read_text())
    if isinstance(data, dict):
        data = data.get("items", data.get("examples", data))
    if not isinstance(data, list):
        raise ValueError("calibration data must be a list or a dict with 'items'")
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--calibration-data", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--k", type=int, default=57)
    parser.add_argument(
        "--normalization", choices=("num_items_in_batch", "manual"),
        default="num_items_in_batch",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=20261201)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision or None, local_files_only=True
    )
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision or None,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
    ).to(args.device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    examples = load_examples(args.calibration_data)
    encoded = encode_calibration_examples(
        tokenizer, examples, max_length=args.max_length
    )
    collator = LIntendedCollator(
        DataCollatorForSeq2Seq(
            tokenizer, pad_to_multiple_of=8, return_tensors="pt", padding=True
        )
    )
    batches = [
        collator(encoded[start : start + args.batch_size])
        for start in range(0, len(encoded), args.batch_size)
    ]

    layers = model.model.layers
    result = score_batches(
        model,
        batches,
        num_layers=len(layers),
        hidden_size=int(model.config.hidden_size),
        intermediate_size=int(model.config.intermediate_size),
        normalization=args.normalization,
        device=args.device,
    )
    support = select_supports(
        result.scores,
        num_layers=len(layers),
        hidden_size=int(model.config.hidden_size),
        intermediate_size=int(model.config.intermediate_size),
        k=args.k,
        geometry="aligned",
    )
    assert_support_matches_model(model, support)
    manifest = write_scoring_artifacts(
        args.output_dir,
        result.scores,
        support,
        metadata={
            "model": args.model,
            "revision": args.revision or None,
            "calibration_data": os.path.abspath(args.calibration_data),
            "calibration_items": len(examples),
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "k": args.k,
            "normalization": args.normalization,
            "fallback_used": result.fallback_used,
            "total_tokens": result.total_tokens,
            "seed": args.seed,
            "torch": torch.__version__,
            "transformers": __import__("transformers").__version__,
        },
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
