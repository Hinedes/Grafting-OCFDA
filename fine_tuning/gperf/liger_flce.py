"""Opt-in Liger fused linear cross-entropy for G-SELECT training.

This is a numerical protocol change, not a bitwise replacement. Measured on
G-SELECT (Llama-3.2-1B, OCFDA k=57, B=16, T=256, 128 Math17K records):

- 0.326 s/step vs 0.971 s/step for eager HF cross-entropy (2.98x)
- 8.77 GiB vs 17.47 GiB peak reserved (49.8% less)
- 50-step deterministic parity vs eager: max 2.67e-3, mean 1.02e-4 over
  the 48 graft tensors; all 48 exceed 1e-3 at their maximum element.
- Logits are bf16 in both; the gap is where Liger rounds the gradient
  (Liger FLCE diagnosis, 2026-11-23). Loss values agree to ~3e-5 on the first batch.
  Selected with --loss-head liger (or the legacy --use-liger-loss).

Do not call this exact. Use it only as a frozen within-protocol choice for
every arm of a comparison.
"""

from __future__ import annotations

import torch
from transformers import Trainer

from liger_kernel.ops.fused_linear_cross_entropy import (
    LigerFusedLinearCrossEntropyFunction,
)


class LigerLossTrainer(Trainer):
    """Trainer that computes HF's causal-LM loss with Liger FLCE."""

    def __init__(self, *args, liger_chunk_mem_const: int = 8, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.liger_chunk_mem_const = int(liger_chunk_mem_const)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if "labels" not in inputs:
            raise ValueError("LigerLossTrainer requires labels in the training inputs")
        labels = inputs.pop("labels")
        if not hasattr(model, "model") or not hasattr(model, "lm_head"):
            raise ValueError("LigerLossTrainer requires a causal-LM model with .model and .lm_head")

        outputs = model.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            use_cache=False,
            return_dict=True,
        )
        hidden = outputs.last_hidden_state
        shift_hidden = hidden[..., :-1, :].reshape(-1, hidden.shape[-1])
        shift_labels = labels[..., 1:].reshape(-1)

        loss = LigerFusedLinearCrossEntropyFunction.apply(
            shift_hidden,
            model.lm_head.weight,
            shift_labels,
            None,   # bias
            None,   # ce_weight
            -100,   # ignore_index
            0.0,    # lse_square_scale
            0.0,    # label_smoothing
            "sum",  # reduction
            None,   # softcap
            False,  # return_z_loss
            None,   # accum_dtype
            False,  # use_token_scaling
            False,  # return_token_accuracy
            False,  # return_predicted_tokens
            None,   # ce_impl
            None,   # ce_mode
            self.liger_chunk_mem_const,
        )[0]

        if num_items_in_batch is None:
            denominator = (shift_labels != -100).sum().clamp_min(1)
        else:
            denominator = num_items_in_batch
        loss = loss / denominator
        return (loss, outputs) if return_outputs else loss
