"""Exact chunked LM-head cross-entropy (Liger Phase 3; geometry fixed by the 2026-11-23 divergence ladder).

The two LM-head GEMMs run at HF eager's own shapes; only the fp32 cross-entropy is chunked:

  HF eager (transformers 4.48.3 ForCausalLMLoss, autograd)        this module
  lm_head: BF16 GEMM [B*T, H] x [H, V]                             the same GEMM, same shape, into a BF16 buffer
  logits.float(), shift (t < T-1)                                  per chunk of whole sequences: copy_ into FP32
  F.cross_entropy -> aten::_log_softmax  (one call, B*(T-1) rows)  aten::_log_softmax.out per chunk
  F.cross_entropy -> aten::nll_loss_forward (sum or mean)          the same op once over the gathered target
                                                                   log-probs [B*(T-1), 1] (same reduction order)
  backward: aten::nll_loss_backward                                aten::nll_loss_backward.grad_input per chunk
  backward: aten::_log_softmax_backward_data                       the same op (.out) per chunk
  backward of shift + .float(): zero row at t = T-1, round to BF16 copy_ back into the same BF16 buffer, last
                                                                   position zeroed
  backward of lm_head: dLogits [B*T, V] x W                        the same GEMM, same shape

Why this geometry: row-chunked GEMMs select other cuBLAS kernels than eager's full-size GEMM at most shapes
(backward dLogits @ W on chunks, and the forward GEMM on 1-row chunks), whereas fp32 log_softmax and its backward
were measured row-count independent (LIGER_PROMOTION.md, divergence ladder). Memory: one BF16 [B*T, V] buffer
(shared by logits and dLogits) plus bounded FP32 chunk buffers, instead of eager's FP32 [B*T, V] copies.

The gradient computed during the forward pass assumes the upstream gradient HF would deliver: fp32(1)/N for
loss_sum / N, or 1 for the mean reduction. backward() checks the actual upstream gradient bit for bit; any
other value recomputes with it, so the result never depends on that assumption.

Validated envelope (VALIDATED): the platform key (GPU, torch build, transformers, hidden, vocab, chunk_mem_const)
and the (batch, seq len) range a GPU sweep verified bit for bit at every point. With require_validated=True (loss
head "auto") anything else runs eager with a recorded reason; require_validated=False (explicit "exact_chunked")
keeps only the structural guards (qualification of a new platform).
"""

from __future__ import annotations

from collections import Counter

import torch
import transformers
from transformers import Trainer
from transformers.loss.loss_utils import ForCausalLMLoss as _HF_CAUSAL_LM_LOSS
from transformers.models.llama.modeling_llama import LlamaForCausalLM as _HF_LLAMA

from ..foundation.substrate import accelerate_wrapper

# The functions themselves, taken at import: a later class-level patch rebinds the class attribute, so comparing
# against _HF_LLAMA.forward / torch.nn.Linear.forward would follow the patch on both sides.
_HF_LLAMA_FORWARD = _HF_LLAMA.forward
_LINEAR, _LINEAR_FORWARD = torch.nn.Linear, torch.nn.Linear.forward

REDUCTION_MEAN, REDUCTION_SUM = 1, 2  # at::Reduction
IGNORE_INDEX = -100
STATS = Counter()

# (device name, torch, transformers, hidden, vocab, weight dtype, chunk_mem_const) -> (max batch, max seq len,
# seq multiple):
# every (batch 1..max, seq len multiple..max step multiple) label shape was verified bit for bit against the HF eager
# head (loss and input gradient) under both deterministic and default cuBLAS settings (LIGER_PROMOTION.md, sweep 2:
# 512/512 x 2). Nothing outside the swept grid is claimed.
VALIDATED = {
    ("NVIDIA GeForce RTX 5070 Ti", "2.11.0+cu128", "4.48.3", 2048, 128256, "torch.bfloat16", 8): (16, 256, 8),
}


def chunk_rows(rows: int, hidden: int, vocab: int, chunk_mem_const: int = 8) -> int:
    """Liger 0.8.5's chunk rule (fused_linear_cross_entropy.py:103-105)."""
    inc = -(-vocab // (chunk_mem_const * hidden))
    size = -(-rows // inc)
    return min(1 << (size - 1).bit_length(), rows)


def _chunks(hidden, weight, labels, grad_scale, reduction, total_weight, rows, want_grad, debug=None):
    """hidden [B, T, H], labels [B, T] (unshifted, as HF receives them). Returns (target log-probs [B*(T-1), 1]
    fp32, grad_hidden [B, T, H] or None)."""
    b, t, hd = hidden.shape
    v = weight.shape[0]
    dev = hidden.device
    full = torch.mm(hidden.reshape(b * t, hd), weight.t())  # eager's lm_head GEMM shape, BF16 [B*T, V]
    fv = full.view(b, t, v)
    seqs = max(1, rows // (t - 1))  # whole sequences per CE chunk
    n_max = min(seqs, b) * (t - 1)
    upcast = torch.empty((n_max, v), dtype=torch.float32, device=dev)
    logsm = torch.empty_like(upcast)
    gin = torch.empty_like(upcast) if want_grad else None
    shifted = labels[:, 1:]
    logp = torch.zeros((b, t - 1), dtype=torch.float32, device=dev)
    for b0 in range(0, b, seqs):
        b1 = min(b0 + seqs, b)
        n = (b1 - b0) * (t - 1)
        up, ls = upcast[:n], logsm[:n]
        if debug is not None and "logits" in debug:
            debug["logits"].view(b, t - 1, v)[b0:b1].copy_(fv[b0:b1, :-1])
        up.view(b1 - b0, t - 1, v).copy_(fv[b0:b1, :-1])
        torch.ops.aten._log_softmax.out(up, 1, False, out=ls)
        y = shifted[b0:b1].reshape(-1)
        logp[b0:b1] = ls.gather(1, y.clamp_min(0).unsqueeze(1)).view(b1 - b0, t - 1)
        if want_grad:
            torch.ops.aten.nll_loss_backward.grad_input(grad_scale, ls, y, None, reduction, IGNORE_INDEX,
                                                        total_weight, grad_input=up)
            torch.ops.aten._log_softmax_backward_data.out(up, ls, 1, torch.float32, out=gin[:n])
            fv[b0:b1, :-1].copy_(gin[:n].view(b1 - b0, t - 1, v))  # BF16 rounding, into rows already consumed
            if debug is not None and "dlogits" in debug:
                debug["dlogits"].view(b, t - 1, v)[b0:b1].copy_(fv[b0:b1, :-1])
    grad_hidden = None
    if want_grad:
        fv[:, -1].zero_()  # eager's shift backward: no gradient into the last position's logits
        grad_hidden = torch.mm(full, weight).view(b, t, hd)  # eager's lm_head backward GEMM shape
    return logp.view(-1, 1), grad_hidden


class ExactChunkedCE(torch.autograd.Function):
    """HF-eager-exact causal-LM cross-entropy (sum or mean over targets labels[:, 1:]) of hidden @ weight.T.

    hidden [B, T, H] (dtype of weight), weight [V, H] (no grad), labels [B, T] long, unshifted.
    expected_grad: the 0-dim fp32 upstream gradient the caller will deliver (fp32(1)/N for loss/N, 1 for mean).
    rows: CE chunk size in rows (rounded down to whole sequences, at least one).
    """

    @staticmethod
    def forward(ctx, hidden, weight, labels, reduction, expected_grad, rows, debug=None):
        target = labels[:, 1:].reshape(-1)
        valid = target != IGNORE_INDEX
        if (valid & ((target < 0) | (target >= weight.shape[0]))).any():  # eager's cross_entropy rejects these too
            raise ValueError(f"labels must be in [0, {weight.shape[0]}) or {IGNORE_INDEX}")
        total_weight = valid.sum().to(torch.float32)
        want = ctx.needs_input_grad[0]
        logp, grad_hidden = _chunks(hidden, weight, labels, expected_grad, reduction, total_weight, rows, want,
                                    debug)
        tgt = torch.where(valid, torch.zeros_like(target), torch.full_like(target, IGNORE_INDEX))
        loss, tw = torch.ops.aten.nll_loss_forward(logp, tgt, None, reduction, IGNORE_INDEX)
        if debug is not None:
            debug["neg_logp"] = -logp.squeeze(1)
            debug["total_weight"] = tw
        ctx.save_for_backward(hidden, weight, labels, total_weight, expected_grad, grad_hidden)
        ctx.reduction, ctx.rows = reduction, rows
        return loss

    @staticmethod
    def backward(ctx, grad_out):
        hidden, weight, labels, total_weight, expected, grad_hidden = ctx.saved_tensors
        g = grad_out.detach().to(torch.float32).reshape(())
        if grad_hidden is not None and torch.equal(g.view(torch.int32), expected.reshape(()).view(torch.int32)):
            STATS["backward_precomputed"] += 1
        else:
            STATS["backward_recomputed"] += 1
            _, grad_hidden = _chunks(hidden, weight, labels, g.contiguous(), ctx.reduction, total_weight, ctx.rows,
                                     True)
        return (grad_hidden, None, None, None, None, None, None)[: len(ctx.needs_input_grad)]


def ineligible(model, labels) -> str | None:
    """Reason the exact chunked head cannot stand in for HF's eager loss, or None."""
    if type(model).__name__ != "LlamaForCausalLM":
        return "model_type"
    if type(model).forward is not _HF_LLAMA_FORWARD:  # the exact path reproduces HF 4.48.3's forward, not another
        return "model_forward"
    if getattr(model, "loss_function", None) is not _HF_CAUSAL_LM_LOSS:  # _loss_function / loss_type overrides
        return "loss_function"
    head = model.lm_head
    if type(head) is not _LINEAR:  # the exact path uses head.weight and never calls head.forward
        return "lm_head_type"
    if "forward" in vars(head) or type(head).forward is not _LINEAR_FORWARD:
        return "lm_head_forward_override"
    if head.bias is not None:
        return "lm_head_bias"
    if getattr(model.config, "vocab_size", None) != head.weight.shape[0]:  # eager views logits by config.vocab_size
        return "vocab_size"
    if head.weight.requires_grad:
        return "lm_head_trainable"
    if head._forward_hooks or head._forward_pre_hooks or head._backward_hooks or head._backward_pre_hooks:
        return "lm_head_hooks"
    if (model._forward_hooks or model._forward_pre_hooks or model._backward_hooks
            or model._backward_pre_hooks):  # the exact path calls model.model, not model
        return "model_hooks"
    if "forward" in vars(model) and not accelerate_wrapper(model):  # only Accelerate's own wrapper is replicated
        return "forward_override"
    g = torch.nn.modules.module
    if g._global_forward_hooks or g._global_forward_pre_hooks or g._global_backward_hooks or g._global_backward_pre_hooks:
        return "global_hooks"
    if getattr(model.config, "final_logit_softcapping", None):
        return "softcapping"
    if not head.weight.is_cuda:
        return "not_cuda"
    if labels is None:
        return "no_labels"
    if torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") != head.weight.dtype:
        return "autocast_dtype"
    return None


def envelope_reason(weight, labels, chunk_mem_const) -> str | None:
    """Reason (weight, labels [B, T]) lie outside VALIDATED, or None."""
    key = (torch.cuda.get_device_name(weight.device), torch.__version__, transformers.__version__,
           weight.shape[1], weight.shape[0], str(weight.dtype), int(chunk_mem_const))
    limits = VALIDATED.get(key)
    if limits is None:
        return "unvalidated_platform"
    max_b, max_t, multiple = limits
    if not (labels.shape[0] <= max_b and multiple <= labels.shape[1] <= max_t and labels.shape[1] % multiple == 0):
        return "unvalidated_shape"
    return None


class ExactChunkedLossTrainer(Trainer):
    """Trainer whose causal-LM loss is ExactChunkedCE; anything outside the envelope runs HF eager."""

    def __init__(self, *args, chunk_mem_const: int = 8, require_validated: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.chunk_mem_const = int(chunk_mem_const)
        self.require_validated = bool(require_validated)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inner = self.accelerator.unwrap_model(model)
        reason = None
        if not (inner.training and torch.is_grad_enabled()):
            reason = "not_training"  # evaluation loss: no gradient to save memory on, so keep the eager oracle
        elif self.label_smoother is not None or self.compute_loss_func is not None:
            reason = "custom_loss"
        elif self.args.torch_compile:
            reason = "torch_compile"  # no measured parity for the exact head under torch.compile
        elif getattr(self.accelerator, "distributed_type", "NO") != "NO" or self.args.n_gpu > 1:
            reason = "distributed"  # the exact path calls the unwrapped model: DDP/FSDP/DeepSpeed would be bypassed
        elif not self.model_accepts_loss_kwargs:
            reason = "loss_kwargs"  # HF then computes a mean loss and rescales by gradient accumulation itself
        elif getattr(self.args, "past_index", -1) >= 0:
            reason = "past_index"  # eager stores outputs[past_index] in self._past; the exact path has no such output
        reason = reason or ineligible(inner, inputs.get("labels"))
        amp = {"bf16": torch.bfloat16, "fp16": torch.float16}.get(getattr(self.accelerator, "mixed_precision", "no"))
        if reason is None and amp is not None and amp != inner.lm_head.weight.dtype:
            reason = "autocast_dtype"
        if reason is None and not set(inputs) <= {"input_ids", "attention_mask", "labels"}:
            reason = "extra_inputs"
        if reason is None and (inputs["labels"].dim() != 2 or inputs["labels"].shape[1] < 2):
            reason = "label_shape"
        if reason is None and self.require_validated:
            reason = envelope_reason(inner.lm_head.weight, inputs["labels"], self.chunk_mem_const)
        if reason is not None:
            STATS["fallback:" + reason] += 1
            return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                        num_items_in_batch=num_items_in_batch)
        labels = inputs.pop("labels")
        with self.accelerator.autocast():  # the same mixed-precision context Accelerate's forward wrapper applies
            outputs = inner.model(input_ids=inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
                                  use_cache=False, return_dict=True)
        hidden = outputs.last_hidden_state
        if hidden.dtype != inner.lm_head.weight.dtype:
            raise RuntimeError("hidden/lm_head dtype mismatch inside the exact head")
        labels = labels.to(hidden.device)
        weight = inner.lm_head.weight
        b, t, hd = hidden.shape
        rows = chunk_rows(b * (t - 1), hd, weight.shape[0], self.chunk_mem_const)
        one = torch.ones((), dtype=torch.float32, device=hidden.device)
        if num_items_in_batch is None:
            loss = ExactChunkedCE.apply(hidden, weight, labels, REDUCTION_MEAN, one, rows)
        else:
            loss = ExactChunkedCE.apply(hidden, weight, labels, REDUCTION_SUM, one / num_items_in_batch,
                                        rows) / num_items_in_batch
        if self.args.average_tokens_across_devices and self.model_accepts_loss_kwargs:
            loss = loss * self.accelerator.num_processes
        STATS["exact_head"] += 1
        return (loss, outputs) if return_outputs else loss
