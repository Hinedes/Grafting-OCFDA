"""G-PERF evaluation inside a training process.

evaluation_view(model)
    Accelerate's prepare() replaces the model's bound ``forward`` with an instance attribute that runs the original
    forward under autocast and converts outputs to FP32; the original is kept as ``model._original_forward``.
    G-PERF's per-layer state guard (correctly) refuses its graphs under that wrapper. Inside this scope the model's
    own forward is exposed, the model is in eval mode and grad is disabled. On exit, normal or exceptional, the
    exact previous ``forward`` instance attribute (the same object), training mode and grad mode are restored.
    Nothing of Accelerate's state is modified: no unwrap_model(keep_fp32_wrapper=False), no re-prepare.
    Not reentrant; single-threaded use only (a concurrent training step would run without the wrapper).

storage_layout(model) is the rule fine_tuning.gperf.backend.decoder_for uses to reuse or recapture its graphs.
"""

from __future__ import annotations

from contextlib import contextmanager

import torch

_ACTIVE = set()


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
    original = d.get("_original_forward")
    if had_attr and original is None:
        raise RuntimeError("model.forward is replaced by an unknown wrapper; refusing to evaluate through it")
    if original is not None and (getattr(original, "__self__", None) is not model
                                 or getattr(original, "__func__", None) is not type(model).forward):
        raise RuntimeError("model._original_forward is not this model's class forward")
    modes = [(m, m.training) for m in model.modules()]  # restored per module: mixed train/eval states survive
    _ACTIVE.add(id(model))
    try:
        if had_attr:
            d["forward"] = original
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
        _ACTIVE.discard(id(model))
