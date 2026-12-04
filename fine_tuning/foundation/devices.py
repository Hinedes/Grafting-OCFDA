"""FD execution conditions: which local device a training operation runs on, and when CPU execution is admitted.

Discovery is local only: it never reaches another host. A supported accelerator (CUDA, ROCm through torch's ``cuda``
device type) is used when present. Without one, CPU execution is admitted automatically only for hosts small enough
that CPU training is an expected cost (``CPU_FALLBACK_MAX_HOST_PARAMETERS``); a larger host on CPU needs an explicit
``device="cpu"``. Every decision is returned with its source so the caller can disclose and record it.
"""

from __future__ import annotations

from typing import Optional

import torch

CPU_FALLBACK_MAX_HOST_PARAMETERS = 50_000_000
"""Largest host (parameters) trained on CPU without an explicit request: about the size of a test or toy model."""


def resolve_device(requested: Optional[str], host_parameters: Optional[int]) -> dict:
    """Resolve the training device. Returns {"device", "source", "reason"}; raises RuntimeError when refused.

    ``source`` is "explicit" (the caller named the device), "detected" (a local accelerator was found) or
    "fallback" (no accelerator; CPU admitted by the size policy).
    """

    if requested not in (None, "auto"):
        device = torch.device(requested)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(f"device {requested!r} was requested but no CUDA device is available")
        return {"device": str(device), "source": "explicit", "reason": "requested"}
    if torch.cuda.is_available():
        return {"device": "cuda", "source": "detected",
                "reason": f"local accelerator: {torch.cuda.get_device_name(0)}"}
    if host_parameters is None:
        raise RuntimeError("no local GPU was found and the host size is unknown; CPU training is not started "
                           "automatically. Pass --device cpu to train on CPU.")
    if host_parameters > CPU_FALLBACK_MAX_HOST_PARAMETERS:
        raise RuntimeError(f"no local GPU was found; CPU training of a {host_parameters:,}-parameter host exceeds "
                           f"the automatic CPU limit of {CPU_FALLBACK_MAX_HOST_PARAMETERS:,}. "
                           "Pass --device cpu to train on CPU anyway.")
    return {"device": "cpu", "source": "fallback",
            "reason": f"no local GPU; host has {host_parameters:,} parameters, within the automatic CPU limit of "
                      f"{CPU_FALLBACK_MAX_HOST_PARAMETERS:,}"}
