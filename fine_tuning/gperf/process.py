"""Scoped evaluator-process settings for the G-PERF backend.

Owner decision (2026-11-22): one CPU intra-op thread and fill_uninitialized_memory=False are approved for the
experimental evaluator process only, with deterministic algorithms kept on. evaluator_process() applies both
and restores the previous values on exit; the G-PERF backend takes the reference path unless this scope is
active, so neither setting can reach training. Training entry points never enter it.
The intended use is a dedicated evaluation process (supertuning-eval --decode_backend gperf).
"""

from contextlib import contextmanager

import torch

_STATE = {"active": False}


def active():
    return _STATE["active"]


@contextmanager
def evaluator_process():
    if _STATE["active"]:
        raise RuntimeError("evaluator_process is not reentrant")
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("the G-PERF backend is validated only with torch.use_deterministic_algorithms(True)")
    det = torch.utils.deterministic
    threads, fill = torch.get_num_threads(), det.fill_uninitialized_memory
    torch.set_num_threads(1)
    det.fill_uninitialized_memory = False
    _STATE["active"] = True
    try:
        yield
    finally:
        _STATE["active"] = False
        det.fill_uninitialized_memory = fill
        torch.set_num_threads(threads)
