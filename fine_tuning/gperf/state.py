"""State contract shared by the graph blocks (ported verbatim from the G-PERF graph_mlp component).

graph_state(mlp) is the hashable state a captured OCFDA MLP depends on, or None when the MLP is not capturable:
module identities, OCFDA flags, Graft/host storage identities, the Graft support version counter, and the
deterministic-math settings.
"""

import torch

from fine_tuning.graft.ocfda import OCFDALinear

PROJECTIONS = ("gate_proj", "up_proj", "down_proj")


def bits(t):
    """Raw-bit view of a tensor: equal bits, not equal values (+0.0 != -0.0, a NaN equals its own pattern)."""
    if not t.is_floating_point():
        return t
    return t.view({1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}[t.element_size()])


def bitwise_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(bits(a), bits(b))


def math_mode():
    return (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.utils.deterministic.fill_uninitialized_memory, torch.get_float32_matmul_precision(),
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            torch.is_autocast_enabled("cuda"), torch.is_inference_mode_enabled())


def storage(t):
    return None if t is None else (id(t), t.data_ptr(), t.device, t.dtype, t.shape, t.stride())


def graph_state(mlp):
    state = [id(mlp.act_fn), mlp.training, math_mode()]
    for name in PROJECTIONS:
        p = getattr(mlp, name)
        if type(p) is not OCFDALinear or p._forward_hooks or p._forward_pre_hooks:
            return None
        state.append((id(p), p.projection, p.out_features, p.graft_enabled, p.fast_path,
                      *(storage(t) for t in (p.weight, p.bias, p.graft_support, p.graft_delta)),
                      # S1: a captured column write never re-validates its support, so any in-place support edit
                      # must invalidate the graph (the eager path re-validates per version)
                      None if p.graft_support is None else p.graft_support._version))
    return tuple(state)
