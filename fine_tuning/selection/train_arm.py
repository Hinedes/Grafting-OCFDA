#!/usr/bin/env python3
"""G-SELECT training CLI: explicit supports and L-intended objective.

Thin wrapper around ``fine_tuning.finetune.train``. The historical B1 path is
unchanged; this entry point opts into the G-SELECT protocol and metadata.
"""

from __future__ import annotations

import argparse

from fine_tuning.selection.constants import GSELECT_VAL_SET_SIZE, GSELECT_VAL_SPLIT_SEED
from fine_tuning.train.finetune import train
from fine_tuning.selection.arms import ARMS, load_support_with_provenance, method_name


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", default="")
    parser.add_argument("--train-data", required=True)
    parser.add_argument("--artifact-manifest", required=True)
    parser.add_argument("--support-json", required=True)
    parser.add_argument("--arm", required=True, choices=ARMS,
                        help="importance / low: a scoring manifest; random: a random-support manifest")
    parser.add_argument("--support-manifest", required=True,
                        help="manifest binding --support-json to --arm (select_support or arms output)")
    parser.add_argument("--calibration-manifest", default="",
                        help="importance / low: the calibration manifest the scores were taken from (custody)")
    parser.add_argument("--admissible-unit", action="append", default=None,
                        help="calibration unit this experiment admits (repeatable); omitted: no declaration, recorded "
                        "as such")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--cutoff-len", type=int, default=256)
    parser.add_argument("--val-set-size", type=int, default=GSELECT_VAL_SET_SIZE)
    parser.add_argument("--val-split-seed", type=int, default=GSELECT_VAL_SPLIT_SEED)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--save-model", action="store_true")
    parser.add_argument("--loss-head", choices=("auto", "eager", "exact_chunked", "liger"), default=None,
                        help="Training LM-head loss. auto (default): the exact chunked head inside its validated "
                        "envelope, HF eager elsewhere with a recorded reason (bitwise equal either way; see "
                        "LIGER_PROMOTION.md). eager: the unmodified HF reference (opt-out). exact_chunked: the exact "
                        "head with structural guards only (qualifying a new platform). liger: Liger FLCE, "
                        "numerically different, legacy diagnostic.")
    parser.add_argument("--use-liger-loss", action="store_true",
                        help="Legacy spelling of --loss-head liger (numerically different; see liger_flce.py).")
    parser.add_argument("--liger-chunk-mem-const", type=int, default=8,
                        help="Row-chunk constant of the liger and exact_chunked heads (validated: 8).")
    parser.add_argument("--ocfda-fast-path", action="store_true",
                        help="Use index_add_ OCFDA path; measured faster only with a chunked head.")
    args = parser.parse_args()

    if args.use_liger_loss and args.loss_head not in (None, "liger"):
        parser.error(f"--use-liger-loss conflicts with --loss-head {args.loss_head}")
    if args.arm != "random" and not args.calibration_manifest:
        parser.error(f"--arm {args.arm} requires --calibration-manifest")
    payload, provenance = load_support_with_provenance(args.arm, args.support_json, args.support_manifest,
                                                       args.calibration_manifest or None,
                                                       split=(args.val_set_size, args.val_split_seed))
    train(
        base_model=args.model,
        data_path=args.train_data,
        output_dir=args.output_dir,
        adapter_name="ocfda",
        method_name=method_name(args.arm),
        gselect_arm=args.arm,
        support_provenance=provenance,
        admissible_calibration_units=args.admissible_unit,
        model_revision=args.revision,
        tokenizer_revision=args.revision,
        support_seed=None,
        supports=payload["supports"],
        l_intended=True,
        protocol="H01-GSELECT",
        ocfda_geometry=payload["geometry"],
        ocfda_k=payload["k"],
        artifact_manifest_path=args.artifact_manifest,
        batch_size=args.batch_size,
        micro_batch_size=args.micro_batch_size,
        num_epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=0.0,
        cutoff_len=args.cutoff_len,
        val_set_size=args.val_set_size,
        val_split_seed=args.val_split_seed,
        warmup_steps=args.warmup_steps,
        seed=args.seed,
        optimizer_name="adamw",
        bf16=True,
        save_model=args.save_model,
        max_steps=args.max_steps,
        use_liger_loss=args.use_liger_loss,
        loss_head=args.loss_head or ("liger" if args.use_liger_loss else "auto"),
        liger_chunk_mem_const=args.liger_chunk_mem_const,
        ocfda_fast_path=args.ocfda_fast_path,
    )


if __name__ == "__main__":
    main()
