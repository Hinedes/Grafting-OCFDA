"""Scoped evaluator-process settings for the G-PERF backend.

Owner decision (2026-11-22): one CPU intra-op thread and fill_uninitialized_memory=False are approved for the
experimental evaluator process only, with deterministic algorithms kept on. evaluator_process() applies both
and restores the previous values on exit; the G-PERF backend takes the reference path unless this scope is
active, so neither setting can reach training. Training entry points never enter it.
The intended use is a dedicated evaluation process (supertuning-eval --decode_backend gperf): dedicated=True also
turns deterministic algorithms on and TF32 off (G-PERF's validated math), and every setting the scope touches is
restored on exit, normal or exceptional.

reference_settings(): a request G-PERF rejects is reference execution, not G-PERF execution, so it runs under the
settings the process had before the scope (those an explicit reference request runs under), then the evaluator's
again. G-PERF's own block-level eager fallbacks run inside the G-PERF request, under the evaluator's settings.
"""

from contextlib import contextmanager

import torch

_STATE = {"active": False, "reference": None}


def active():
    return _STATE["active"]


def _settings():
    try:  # the CLI's legacy TF32 flags; torch raises reading them once a process used the new fp32_precision API
        tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    except RuntimeError:  # then they are left to that API: not saved, not restored
        tf32 = None, None
    return (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            *tf32, torch.get_num_threads(), torch.utils.deterministic.fill_uninitialized_memory)


def _apply(settings):
    det, warn_only, tf32, cudnn_tf32, threads, fill = settings
    torch.use_deterministic_algorithms(det, warn_only=warn_only)
    if tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32, cudnn_tf32
    torch.set_num_threads(threads)
    torch.utils.deterministic.fill_uninitialized_memory = fill


@contextmanager
def evaluator_process(dedicated=False):
    if _STATE["active"]:
        raise RuntimeError("evaluator_process is not reentrant")
    before = _settings()
    try:
        if dedicated:
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        if not torch.are_deterministic_algorithms_enabled():
            raise RuntimeError("the G-PERF backend is validated only with torch.use_deterministic_algorithms(True)")
        torch.set_num_threads(1)
        torch.utils.deterministic.fill_uninitialized_memory = False
        _STATE.update(active=True, reference=before)
        yield
    finally:
        _STATE.update(active=False, reference=None)
        _apply(before)


@contextmanager
def reference_settings():
    if not _STATE["active"]:
        yield
        return
    evaluator = _settings()
    _apply(_STATE["reference"])
    try:
        yield
    finally:
        _apply(evaluator)
