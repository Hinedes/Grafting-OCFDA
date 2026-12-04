"""G-PERF's training-acceleration capability: the causal-LM loss head TRAIN asks for.

TRAIN states the operation -- the causal-LM cross-entropy over labels[:, 1:] and the gradient of the parameters
below it -- and the numerical contract it needs that operation under: bitwise HF-eager-equal, or a declared
approximation. G-PERF answers which mechanism executes it: the exact chunked head inside its validated envelope,
HF eager outside it, and, on explicit selection only, Liger's fused CE as a declared numerical change. Every answer
carries its fallback accounting. Requested is not executed: `loss_head_report` records the head the process actually
ran, the reasons it fell back to eager, and how each backward pass was produced.

Resolution (`resolve_loss_head`), the Trainer adapter (`trainer_for`), a plain-loop entry point (`causal_lm_loss`),
the session report (`loss_head_report`, `source_revision`) and per-device eligibility (`capabilities`) live here.
The selection, the adoption states and the report are the ones finetune.py uses; this module only exposes them.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess

import torch
from transformers import Trainer

from ..foundation.artifacts import sha256_file

LOSS_HEADS = ("auto", "eager", "exact_chunked", "liger")

# "auto" = exact chunked head inside the validated envelope, eager reference outside it (bitwise HF-eager-equal
# where it runs); "eager" = the reference; "exact_chunked" = qualification mode (structural guards only);
# "liger" = numerically different, explicit selection only.
ADOPTION = {"auto": "active", "eager": "available", "exact_chunked": "available", "liger": "experimental"}

NUMERICS = {"auto": "exact", "eager": "exact", "exact_chunked": "exact", "liger": "approximate"}


def resolve_loss_head(requested=None, *, allow_experimental: bool = False) -> str:
    """The loss head a request resolves to: None means "auto", and an experimental head needs explicit consent."""

    if requested is None:
        return "auto"
    if requested not in LOSS_HEADS:
        raise ValueError(f"loss_head must be one of {LOSS_HEADS}, got {requested!r}")
    if requested == "liger" and not allow_experimental:
        raise ValueError("loss head 'liger' is experimental (numerically different from the reference); select it "
                         "explicitly")
    return requested


def trainer_for(loss_head, chunk_mem_const=8):
    """The Trainer class and constructor kwargs finetune.py selects for this head (the same selection, no more)."""

    trainer_cls, kwargs = Trainer, {}
    if loss_head == "liger":
        from ..train.h01_liger import LigerLossTrainer
        trainer_cls = LigerLossTrainer
        kwargs["liger_chunk_mem_const"] = chunk_mem_const
    elif loss_head in ("auto", "exact_chunked"):
        from ..train import liger_exact
        trainer_cls = liger_exact.ExactChunkedLossTrainer
        kwargs.update(chunk_mem_const=chunk_mem_const, require_validated=loss_head == "auto")
    return trainer_cls, kwargs


def causal_lm_loss(model, input_ids, attention_mask, labels, loss_head="auto", chunk_mem_const=8):
    """Causal-LM loss for a plain training loop (no Trainer), routed and accounted for exactly like the Trainer.

    "auto" and "exact_chunked" run the exact chunked head when this model, device and label shape allow it
    ("auto" also requires the validated envelope); everything else runs the model's own eager loss and records why.
    "eager" is the reference and is not counted. "liger" is Trainer-only and never executes here.
    """

    if loss_head == "liger":
        raise ValueError("loss head 'liger' has no plain-loop entry point: select it through trainer_for")
    if loss_head == "eager":
        return model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss

    from ..train import liger_exact

    reason = None
    if not (model.training and torch.is_grad_enabled()):
        reason = "not_training"
    if reason is None:
        reason = liger_exact.ineligible(model, labels)
    if reason is None and (labels is None or labels.dim() != 2 or labels.shape[1] < 2):
        reason = "label_shape"
    if reason is None and loss_head == "auto":
        reason = liger_exact.envelope_reason(model.lm_head.weight, labels, chunk_mem_const)
    if reason is not None:
        liger_exact.STATS["fallback:" + reason] += 1
        return model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
    hidden = model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False,
                         return_dict=True).last_hidden_state
    weight = model.lm_head.weight
    labels = labels.to(hidden.device)
    b, t, hd = hidden.shape
    rows = liger_exact.chunk_rows(b * (t - 1), hd, weight.shape[0], chunk_mem_const)
    one = torch.ones((), dtype=torch.float32, device=hidden.device)
    loss = liger_exact.ExactChunkedCE.apply(hidden, weight, labels, liger_exact.REDUCTION_MEAN, one, rows)
    liger_exact.STATS["exact_head"] += 1
    return loss


def _exact_head():
    from ..train import liger_exact
    return liger_exact


def stats_snapshot():
    """A copy of the loss-head counters; ``loss_head_report`` takes the difference of two snapshots."""

    from collections import Counter

    return Counter(_exact_head().STATS)


def source_revision() -> dict:
    """The exact head's source identity, plus the checkout's git state when there is one."""

    here = os.path.dirname(os.path.abspath(__file__))
    rev = {"liger_exact_sha256": sha256_file(_exact_head().__file__)}
    try:
        rev["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=here, text=True, stderr=subprocess.DEVNULL
        ).strip()
        rev["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=no"], cwd=here, text=True, stderr=subprocess.DEVNULL
        ).strip())
    except (OSError, subprocess.CalledProcessError):
        rev["git_commit"] = None
    return rev


def loss_head_report(requested, stats, chunk_mem_const, session=None) -> dict:
    """Requested vs actual training loss head for this training session only (one train() call, the global steps
    in session): actual, training_calls, fallback_reasons, eval_loss_calls_eager and backward count this process's
    calls. A resumed run's earlier sessions are not included; the counters are deliberately not checkpointed."""

    report = {"requested": requested, "scope": "training_session", "session": session,
              "chunk_mem_const": int(chunk_mem_const), "source": source_revision()}
    if requested in ("eager", "liger"):
        report.update(actual=requested, fallback_reasons={},
                      exactness="non-exact legacy diagnostic (Liger FLCE)" if requested == "liger"
                      else "reference (HF eager)")
        return report
    exact = stats["exact_head"]
    fallbacks = {k.split(":", 1)[1]: v for k, v in stats.items() if k.startswith("fallback:")}
    eval_calls = fallbacks.pop("not_training", 0)
    actual = "exact_chunked" if exact and not fallbacks else "eager" if fallbacks and not exact else (
        "mixed" if exact else "none")
    report.update(
        actual=actual, training_calls={"exact_chunked": exact, "eager": sum(fallbacks.values())},
        fallback_reasons=fallbacks, eval_loss_calls_eager=eval_calls,
        backward={"precomputed": stats["backward_precomputed"], "recomputed": stats["backward_recomputed"]},
        exactness="bitwise HF-eager-equal inside the validated envelope; eager fallback outside it"
        if requested == "auto" else "structural guards only; validated envelope not enforced (qualification mode)",
        envelope={" | ".join(map(str, k)): {"max_batch": v[0], "max_seq_len": v[1], "seq_multiple": v[2]}
                  for k, v in _exact_head().VALIDATED.items()},
    )
    return report


def capabilities(device_type: str) -> dict:
    """Per loss head: adoption state, numerical contract and whether this device can run it at all.

    Eligibility is structural -- the device type, and for Liger the kernel package's presence, which is checked
    without importing it -- not the validated envelope: an eligible "auto" head still runs eager outside
    VALIDATED, and records that reason at run time.
    """

    cuda = device_type == "cuda"
    kernel = importlib.util.find_spec("liger_kernel") is not None
    caps = {}
    for head in LOSS_HEADS:
        if head == "liger":
            reason = None if cuda and kernel else ("no_liger_kernel" if cuda else "not_cuda")
            eligible = reason is None
        elif head == "eager":
            reason, eligible = None, True
        else:  # exact chunked head: its GEMMs and the validated envelope are CUDA
            reason, eligible = (None, True) if cuda else ("not_cuda", False)
        caps[head] = {"adoption": ADOPTION[head], "numerics": NUMERICS[head], "eligible_on_device": eligible,
                      "reason": reason}
    return caps
