"""G-PERF evaluation inside a training process.

evaluation_view(model)
    Accelerate's prepare() replaces the model's bound ``forward`` with an instance attribute that runs the original
    forward under autocast and converts outputs to FP32; the original is kept as ``model._original_forward``.
    G-PERF's per-layer state guard (correctly) refuses its graphs under that wrapper. Inside this scope the model's
    own forward is exposed, the model is in eval mode and grad is disabled. The own forward is exposed only when
    accelerate_wrapper(model) holds; any other instance ``forward`` (a custom wrapper, one stacked on Accelerate's,
    Accelerate's around a custom forward, a double prepare) stays in place, and G-PERF's request check then rejects
    the request to the reference path, which runs that forward. On exit, normal or exceptional, the
    exact previous ``forward`` instance attribute (the same object), training mode and grad mode are restored.
    Nothing of Accelerate's state is modified: no unwrap_model(keep_fp32_wrapper=False), no re-prepare.
    Not reentrant; single-threaded use only (a concurrent training step would run without the wrapper).

accelerate_wrapper(model)
    True iff ``model.forward`` is exactly what Accelerate's native-AMP prepare() installs around the model's own
    class forward (accelerate 1.3: MethodType(convert_outputs_to_fp32(autocast(type(model).forward)), model), with
    ``_original_forward`` the bound class forward). The optimized paths (this view, the exact loss head) stand in
    only for that wrapper; for anything else they run the model's forward unchanged.

outside_view(model)
    Inside evaluation_view(model): the model exactly as the view found it (the prepared forward, every module's
    mode, the grad mode) for the scope, then the view again, also on an exception. Outside a view: no-op. G-PERF's
    request-level reference fallback runs in it, so a rejected request executes what an explicit reference request
    executes (Accelerate's autocast and FP32 output conversion included).

storage_layout(model) is the rule fine_tuning.gperf.backend.decoder_for uses to reuse or recapture its graphs.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

from ..foundation.substrate import accelerate_wrapper

_ACTIVE = {}  # id(model) -> what the active view replaced: (had_attr, previous forward, module modes, grad mode)


def storage_layout(model):
    items = list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False))
    return tuple((n, t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.device) for n, t in items)


@contextmanager
def evaluation_view(model):
    if id(model) in _ACTIVE:
        raise RuntimeError("evaluation_view is not reentrant")
    d = model.__dict__
    had_attr = "forward" in d
    previous = d.get("forward")
    modes = [(m, m.training) for m in model.modules()]  # restored per module: mixed train/eval states survive
    _ACTIVE[id(model)] = (had_attr, previous, modes, torch.is_grad_enabled())
    try:
        if accelerate_wrapper(model):  # anything else stays in place: G-PERF rejects it and reference runs it
            d["forward"] = d["_original_forward"]
        model.eval()
        with torch.no_grad():
            yield model
    finally:
        if had_attr:
            d["forward"] = previous
        else:
            d.pop("forward", None)
        for m, flag in modes:
            m.training = flag
        _ACTIVE.pop(id(model), None)


@contextmanager
def outside_view(model):
    state = _ACTIVE.get(id(model))
    if state is None:
        yield model
        return
    had_attr, previous, modes, grad = state
    d = model.__dict__
    view_forward = d.get("forward")
    if had_attr:
        d["forward"] = previous
    for m, flag in modes:
        m.training = flag
    try:
        with torch.set_grad_enabled(grad):
            yield model
    finally:
        if had_attr:
            d["forward"] = view_forward
        model.eval()
