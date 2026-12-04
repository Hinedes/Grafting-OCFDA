"""FD substrate recognition: Accelerate's native-AMP forward wrapper."""

from __future__ import annotations

from types import MethodType

import torch


def _codes():
    from accelerate.utils.operations import convert_outputs_to_fp32

    return convert_outputs_to_fp32(lambda: None).__code__, torch.autocast("cpu")(lambda: None).__code__


def accelerate_wrapper(model):
    d = model.__dict__
    fwd, orig, own = d.get("forward"), d.get("_original_forward"), type(model).forward
    if not (type(fwd) is MethodType and fwd.__self__ is model and type(orig) is MethodType
            and orig.__self__ is model and orig.__func__ is own):
        return False
    try:
        from accelerate.utils.operations import ConvertOutputsToFp32

        convert_code, autocast_code = _codes()
    except ImportError:
        return False
    outer = fwd.__func__  # convert_outputs_to_fp32's forward -> ConvertOutputsToFp32 -> autocast's decorate_autocast
    conv = getattr(outer, "__wrapped__", None)
    inner = getattr(conv, "model_forward", None)
    return (getattr(outer, "__code__", None) is convert_code and type(conv) is ConvertOutputsToFp32
            and getattr(inner, "__code__", None) is autocast_code and getattr(inner, "__wrapped__", None) is own)
