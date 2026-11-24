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

_STATE = {"active": False, "reference": None, "dedicated": False}
# torch.backends nodes of the fp32_precision API (torch >= 2.9; absent nodes are skipped)
_NODES = ("", "cuda.matmul", "cudnn", "cudnn.conv", "cudnn.rnn", "mkldnn", "mkldnn.matmul", "mkldnn.conv", "mkldnn.rnn")


def active():
    return _STATE["active"]


def _nodes():
    found = []
    for path in _NODES:
        node = torch.backends
        for part in filter(None, path.split(".")):
            node = getattr(node, part, None)
        if hasattr(node, "fp32_precision"):
            found.append(node)
    return found


def _read(get):
    try:
        return get()
    except RuntimeError:  # torch raises reading a legacy precision flag once the new API set that backend
        return None


def _precision():
    """The whole fp32 precision state, as readable: matmul precision ("medium" included), the legacy TF32 flags (None
    when torch refuses to read them) and every fp32_precision node."""
    return (_read(torch.get_float32_matmul_precision), _read(lambda: torch.backends.cudnn.allow_tf32),
            _read(lambda: torch.backends.cuda.matmul.allow_tf32), tuple(n.fp32_precision for n in _nodes()))


def _restore_precision(state):
    """Exact for every state probed on torch 2.11 (defaults, legacy flags, set_float32_matmul_precision including
    "medium", the new API at the global, matmul, cuDNN or conv node), getter readability included: the legacy setters
    restore what was readable, then the nodes they left different are written back."""
    if _precision() == state:
        return
    matmul, cudnn, _, values = state
    if matmul is not None:
        torch.set_float32_matmul_precision(matmul)
    if cudnn is not None:
        torch.backends.cudnn.allow_tf32 = cudnn
    for node, value in zip(_nodes(), values):
        if node.fp32_precision != value:
            node.fp32_precision = value


def _settings():
    return (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.get_num_threads(), torch.utils.deterministic.fill_uninitialized_memory, _precision())


def _apply(settings):
    det, warn_only, threads, fill, precision = settings
    torch.use_deterministic_algorithms(det, warn_only=warn_only)
    torch.set_num_threads(threads)
    torch.utils.deterministic.fill_uninitialized_memory = fill
    _restore_precision(precision)


def _enter(dedicated):
    if dedicated:  # the qualified CLI's writes, unchanged
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if not torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("the G-PERF backend is validated only with torch.use_deterministic_algorithms(True)")
    torch.set_num_threads(1)
    torch.utils.deterministic.fill_uninitialized_memory = False


@contextmanager
def evaluator_process(dedicated=False):
    if _STATE["active"]:
        raise RuntimeError("evaluator_process is not reentrant")
    before = _settings()
    try:
        _enter(dedicated)
        if dedicated and _precision()[1:3] != (False, False):
            # TF32 off did not take (the new fp32_precision API keeps cuDNN or matmul TF32): outside the validated
            # math, so the scope stays inactive and every request takes reference under the process's own settings
            _apply(before)
        else:
            _STATE.update(active=True, reference=before, dedicated=dedicated)
        yield
    finally:
        _STATE.update(active=False, reference=None, dedicated=False)
        _apply(before)


@contextmanager
def reference_settings():
    if not _STATE["active"]:
        yield
        return
    _apply(_STATE["reference"])
    try:
        yield
    finally:
        _enter(_STATE["dedicated"])  # from the restored entry state: the evaluator's settings exactly as at entry
