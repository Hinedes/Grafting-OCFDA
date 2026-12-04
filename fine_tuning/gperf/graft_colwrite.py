"""Graft column-write block (G-PERF, opt-in; ported from the validated Pass-3 graft_colwrite.py bb216567...,
with Triton optional so CPU-only installs import this module): OCFDA gate/up correction with the deterministic scatter_ replaced by a column-write kernel.

OCFDALinear.forward (exact default path, gate/up) builds  scattered = zeros(...); scattered.scatter_(-1, support, d)
and returns result + scattered. Under torch.use_deterministic_algorithms(True), scatter_ runs the sort-based
deterministic index_put_ (~20 kernels per call; 2.08 ms per decode step in Pass 3 Stage A). With UNIQUE in-bounds
support indices a scatter is a plain copy: scattered[n, support[k]] = d[n, k]. This block keeps every other
statement of the original forward literally (F.linear, autocast-off, .to(fp32), matmul, .to(bf16), zeros, final
add) and replaces only the scatter_ call by one Triton kernel that copies the 57 BF16 values per row bit-for-bit.
Hence scattered, and the returned tensor, are bitwise identical by construction.

Contract (anything else -> the unmodified OCFDALinear.forward, counted):
  gate/up projection, graft enabled, not fast_path, grad disabled, CUDA BF16 result, contiguous operands,
  support verified unique and in [0, out_features) for its current (storage, version).
Installed by scope(): class-level patch of OCFDALinear.forward (graphs captured inside the scope embed the kernel;
capture separate banks for the reference and for this block).
"""

from collections import Counter
import weakref
from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import torch
import torch.nn.functional as F

from fine_tuning.graft.ocfda import OCFDALinear

ORIGINAL_FORWARD = OCFDALinear.forward
STATS = Counter()
_VERIFIED = {}  # id(support) -> (weakref to that tensor, layout/version key, ok); dies with the tensor


try:  # Triton is only needed on CUDA; CPU-only installs import this module and always take the fallback
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - depends on the install
    triton = tl = None

if triton is not None:
    @triton.jit
    def _column_write(dst, src, idx, n_dst, n_sel, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, BLOCK)
        m = k < n_sel
        cols = tl.load(idx + k, mask=m, other=0)
        vals = tl.load(src + row * n_sel + k, mask=m)
        tl.store(dst + row * n_dst + cols, vals, mask=m)


def column_write(dst, idx, src):
    """dst[..., idx[k]] = src[..., k] for unique idx; dst/src contiguous, same dtype."""
    n_dst, n_sel = dst.shape[-1], src.shape[-1]
    rows = src.numel() // n_sel
    _column_write[(rows,)](dst, src, idx, n_dst, n_sel, BLOCK=triton.next_power_of_2(n_sel))


def _support_ok(support, out_features):
    # The kernel reads idx + k: a contiguous 1-D long tensor of unique in-range indices. Cached per tensor (weakly,
    # so a freed tensor's id/address cannot be reused by a new one) and re-checked when its storage or version moves.
    # .data can swap a tensor's layout without moving its pointer or version: the key covers the full layout
    key = (support.data_ptr(), tuple(support.shape), support.stride(), support.dtype, support._version, out_features)
    hit = _VERIFIED.get(id(support))
    if hit is not None and hit[0]() is support and hit[1] == key:  # same live tensor, same storage and version
        return hit[2]
    s = support.detach()
    ok = bool(s.ndim == 1 and s.is_contiguous() and s.dtype == torch.long and s.numel() > 0)
    if ok:
        c = s.cpu()  # once per support version (outside capture: warm-up runs first)
        ok = int(c.min()) >= 0 and int(c.max()) < out_features and torch.unique(c).numel() == c.numel()
    i = id(support)

    def drop(r, i=i):  # the tensor died: its id may now be reused by a different tensor
        if _VERIFIED.get(i, (None,))[0] is r:
            del _VERIFIED[i]
    _VERIFIED[i] = (weakref.ref(support, drop), key, ok)
    return ok


def _eligible(self, input):
    return (triton is not None and self.graft_enabled and not self.fast_path
            and input.is_cuda and not torch.is_grad_enabled() and self.weight.dtype == torch.bfloat16
            and self.graft_support.is_cuda and _support_ok(self.graft_support, self.out_features))


def forward(self, input):
    if self.projection not in {"gate_proj", "up_proj"}:  # Down has no scatter: outside this block, not counted
        return ORIGINAL_FORWARD(self, input)
    if not _eligible(self, input):
        STATS["fallback"] += 1
        return ORIGINAL_FORWARD(self, input)
    result = F.linear(input, self.weight, self.bias)
    autocast_off = torch.autocast(device_type="cuda", enabled=False) if input.device.type == "cuda" else nullcontext()
    with autocast_off:
        delta_input = input.to(dtype=self.graft_delta.dtype)
        selected_delta = torch.matmul(delta_input, self.graft_delta.transpose(0, 1))
        selected_delta = selected_delta.to(dtype=result.dtype)
        shape = (*selected_delta.shape[:-1], self.out_features)
        scattered = torch.zeros(shape, dtype=result.dtype, device=result.device)
        indices = self.graft_support.to(device=result.device)
        # original: scattered.scatter_(-1, indices.expand(selected_delta.shape[:-1] + (indices.numel(),)), selected_delta)
        column_write(scattered, indices, selected_delta.contiguous())
        STATS["kernel"] += 1
        return result + scattered


@contextmanager
def scope():
    with patch.object(OCFDALinear, "forward", forward):
        yield STATS
