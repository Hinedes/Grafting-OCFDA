#!/usr/bin/env python3
"""H01 importance-scoring CLI.

Scores a calibration pool with the frozen host model, selects 57 aligned
channels per layer, and writes scores, support, and a hashed manifest.

Calibration custody: ``--calibration-manifest`` + ``--unit`` scores one hashed unit of the G-SELECT calibration
manifest (every item re-verified); the legacy ``--calibration-data`` path records the file's SHA-256. ``--selection
bottom`` produces the optional low-importance arm. ``--retain-support`` (repeatable) and the unit's own selected
support are saved as signed mean gradients (``retained.pt``) for the cross-half diagnostic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq

from ..foundation.hosts import TRUST_REMOTE_CODE
from .calibration import manifest_sha256, materialize, read_manifest
from ..protocol.h01_objective import LIntendedCollator, encode_calibration_examples
from .importance_scorer import score_batches, select_supports, write_scoring_artifacts
from ..graft.h01_support import assert_support_matches_model, read_support, support_sha256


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


def load_calibration(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """Examples to score and their custody record."""

    if bool(args.calibration_data) == bool(args.calibration_manifest):
        raise ValueError("give exactly one of --calibration-data or --calibration-manifest")
    if args.calibration_manifest:
        if not args.unit:
            raise ValueError("--calibration-manifest requires --unit")
        manifest = read_manifest(args.calibration_manifest)
        examples = materialize(manifest, args.unit, args.train_data or None)
        return examples, {"manifest": os.path.abspath(args.calibration_manifest),
                          "manifest_sha256": manifest_sha256(manifest), "unit": args.unit,
                          "unit_sha256": manifest["unit_sha256"][args.unit], "items": manifest["units"][args.unit],
                          "source_sha256": manifest["source"]["sha256"]}
    if args.unit:
        raise ValueError("--unit requires --calibration-manifest")
    return load_examples(args.calibration_data), {
        "file": os.path.abspath(args.calibration_data),
        "file_sha256": hashlib.sha256(Path(args.calibration_data).read_bytes()).hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--calibration-data", default="")
    parser.add_argument("--calibration-manifest", default="")
    parser.add_argument("--unit", default="", help="calibration manifest unit, e.g. subset_0, diagnostic, pool")
    parser.add_argument("--train-data", default="", help="Math17K path if it moved since the manifest was built")
    parser.add_argument("--selection", choices=("top", "bottom"), default="top",
                        help="top: importance support (default); bottom: low-importance control arm")
    parser.add_argument("--retain-support", action="append", default=[],
                        help="support.json whose channels' signed mean gradients are saved in retained.pt")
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
        args.model, revision=args.revision or None, trust_remote_code=TRUST_REMOTE_CODE, local_files_only=True
    )
    tokenizer.pad_token_id = 0
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision or None,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=TRUST_REMOTE_CODE, local_files_only=True,
    ).to(args.device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    examples, calibration = load_calibration(args)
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
    shape = dict(num_layers=len(layers), hidden_size=int(model.config.hidden_size),
                 intermediate_size=int(model.config.intermediate_size))
    extra = [read_support(path) for path in args.retain_support]

    def select(scores):
        return select_supports(scores if args.selection == "top" else -scores, k=args.k, geometry="aligned", **shape)

    def retain(scores):  # evaluated before the accumulator is freed
        channels: dict[int, set] = {}
        for payload in [select(scores)] + extra:
            for layer, projections in payload["supports"].items():
                channels.setdefault(int(layer), set()).update(projections["gate_proj"])
        return channels

    result = score_batches(
        model,
        batches,
        normalization=args.normalization,
        device=args.device,
        retain_channels=retain,
        **shape,
    )
    support = select(result.scores)
    assert_support_matches_model(model, support)
    manifest = write_scoring_artifacts(
        args.output_dir,
        result.scores,
        support,
        metadata={
            "model": args.model,
            "revision": args.revision or None,
            "calibration": calibration,
            "calibration_items": len(examples),
            "selection": args.selection,
            "retained_supports": [support_sha256(payload) for payload in extra],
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
    retained_path = Path(args.output_dir) / "retained.pt"
    torch.save(result.retained, retained_path)
    manifest["retained_sha256"] = hashlib.sha256(retained_path.read_bytes()).hexdigest()
    (Path(args.output_dir) / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n",
                                                         encoding="utf-8")
    print(json.dumps(manifest, indent=2, sort_keys=True))



if __name__ == "__main__":
    main()
