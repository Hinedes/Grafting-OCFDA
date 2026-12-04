"""Command-line inspection tools for standalone Graft artifacts."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Mapping

import torch
from transformers import AutoModelForCausalLM

from .graft_artifact import manifest_torch_dtype, read_graft_manifest
from .graft_manage import attach_graft, list_grafts
from ..foundation.hosts import TRUST_REMOTE_CODE
from ..train import request as training_request


def _summary(path: str, manifest: Mapping[str, Any]) -> dict[str, Any]:
    supports = manifest.get("supports") or {}
    return {
        "path": os.path.abspath(path),
        "format_version": manifest.get("format_version"),
        "base_model": manifest.get("base_model"),
        "base_model_revision": manifest.get("base_model_revision"),
        "k": manifest.get("k"),
        "geometry": manifest.get("geometry"),
        "seed": manifest.get("seed"),
        "training_seed": manifest.get("training_seed"),
        "dtype": manifest.get("dtype"),
        "provenance": manifest.get("provenance") or {},
        "support_layers": len(supports),
        "host_tensors": len(manifest.get("host_tensor_hashes") or {}),
    }


def _cmd_list(args: argparse.Namespace) -> int:
    entries = list_grafts(args.directory)
    print(json.dumps(entries, indent=2, sort_keys=True, default=str))
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    manifest = read_graft_manifest(args.artifact)
    print(json.dumps(_summary(args.artifact, manifest), indent=2, sort_keys=True, default=str))
    return 0


def _resolve_host_source(model: str, revision: str | None) -> str:
    if os.path.isdir(model):
        return model
    if revision:
        from huggingface_hub import snapshot_download

        return snapshot_download(model, revision=revision, local_files_only=True)
    return model


def _cmd_verify(args: argparse.Namespace) -> int:
    manifest = read_graft_manifest(args.artifact)
    dtype = manifest_torch_dtype(manifest) or torch.float32
    revision = manifest.get("base_model_revision") if args.model == manifest.get("base_model") else None
    source = _resolve_host_source(args.model, revision)
    model = AutoModelForCausalLM.from_pretrained(
        source,
        torch_dtype=dtype,
        trust_remote_code=TRUST_REMOTE_CODE,
        local_files_only=True,
    )
    model.eval()
    try:
        attach_graft(model, args.artifact)
    except RuntimeError as exc:
        print(f"MISMATCH: {exc}")
        return 1
    print(f"MATCH: {os.path.abspath(args.artifact)} matches {args.model}")
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    model = args.model_pos or args.model
    dataset = args.dataset_pos or args.train_data
    if not model or not dataset:
        raise ValueError("usage: grafting train MODEL DATASET [options]")
    if (args.model_pos and args.model and args.model_pos != args.model) or (
            args.dataset_pos and args.train_data and args.dataset_pos != args.train_data):
        raise ValueError("MODEL/DATASET given twice with different values")
    explicit = {
        "revision": args.revision, "k": args.k, "geometry": args.geometry, "support_seed": args.support_seed,
        "supports_json": args.supports_json, "learning_rate": args.lr, "steps": args.steps,
        "batch_size": args.batch_size, "seed": args.seed, "max_examples": args.max_examples,
        "max_length": args.max_length, "loss_on": args.loss_on, "dtype": args.dtype, "device": args.device,
        "loss_head": args.loss_head, "output_dir": args.output_dir,
        "local_files_only": True if args.local_files_only else None,
    }
    plan = training_request.resolve_request(model, dataset, **explicit)
    print(training_request.disclose(plan), file=sys.stderr, flush=True)
    if args.dry_run:
        print(json.dumps({k: v for k, v in plan.items() if k != "_execution"}, indent=2, sort_keys=True,
                         default=str))
        return 0
    result = training_request.run_request(plan)
    summary = {key: value for key, value in result.items() if key not in {"model", "tokenizer", "manifest"}}
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="grafting")
    subparsers = parser.add_subparsers(dest="command", required=True)

    list_parser = subparsers.add_parser("list", help="List Graft artifacts in a directory")
    list_parser.add_argument("directory")
    list_parser.set_defaults(func=_cmd_list)

    inspect_parser = subparsers.add_parser("inspect", help="Print a Graft manifest summary")
    inspect_parser.add_argument("artifact")
    inspect_parser.set_defaults(func=_cmd_inspect)

    verify_parser = subparsers.add_parser("verify", help="Verify a Graft against a host model")
    verify_parser.add_argument("artifact")
    verify_parser.add_argument("--model", required=True)
    verify_parser.set_defaults(func=_cmd_verify)

    train_parser = subparsers.add_parser(
        "train", help="Train a Graft: grafting train MODEL DATASET (everything else is resolved and disclosed)")
    train_parser.add_argument("model_pos", nargs="?", metavar="MODEL", help="host model: Hugging Face id or directory")
    train_parser.add_argument("dataset_pos", nargs="?", metavar="DATASET",
                              help="training records: JSON list file or Hugging Face dataset id")
    train_parser.add_argument("--model", default=None, help=argparse.SUPPRESS)
    train_parser.add_argument("--train-data", default=None, help=argparse.SUPPRESS)
    train_parser.add_argument("--revision", default=None)
    train_parser.add_argument("--k", type=int, default=None)
    train_parser.add_argument("--geometry", choices=["aligned", "independent"], default=None)
    train_parser.add_argument("--support-seed", type=int, default=None)
    train_parser.add_argument("--supports-json", default=None)
    train_parser.add_argument("--lr", type=float, default=None)
    train_parser.add_argument("--steps", type=int, default=None)
    train_parser.add_argument("--batch-size", type=int, default=None)
    train_parser.add_argument("--seed", type=int, default=None)
    train_parser.add_argument("--max-examples", type=int, default=None)
    train_parser.add_argument("--max-length", type=int, default=None)
    train_parser.add_argument("--loss-on", choices=["response", "all"], default=None)
    train_parser.add_argument("--dtype", choices=["auto", "bf16", "fp16", "fp32"], default=None)
    train_parser.add_argument("--device", default=None, help="default: a local GPU if present (CPU only by policy)")
    train_parser.add_argument("--loss-head", choices=["auto", "eager", "exact_chunked"], default=None)
    train_parser.add_argument("--local-files-only", action="store_true")
    train_parser.add_argument("--output-dir", default=None)
    train_parser.add_argument("--dry-run", action="store_true", help="resolve and disclose without training")
    train_parser.set_defaults(func=_cmd_train)

    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
