"""Beam scorers (G-PERF, opt-in).

BulkBeamScorer: ported from the validated G-PERF decode-pipeline component (beam_bulk.py, BulkBeamScorer only;
the probe-harness imports are replaced by the BEAMS constant). GPU top-k and cache stay on the device; the
unmodified HF BeamSearchScorer.process / finalize run on CPU after a bulk copy of their inputs.

PackedBulkBeamScorer: ported from the validated Pass-2 packed_scorer.py (f4249f97...). One byte-packed
device->host copy of the top-k results per step (the step's only sync), input_ids read from the host shadow,
unmodified HF scoring on CPU, one pinned non-blocking host->device copy of the three outputs. Byte packing is a
reinterpretation, so every value is bit-identical. Without an active shadow of matching shape it behaves exactly
like BulkBeamScorer (counted).
"""

from collections import Counter

import torch
from transformers.generation.beam_search import BeamSearchScorer

from . import host_shadow

BEAMS = 4


class BulkBeamScorer(BeamSearchScorer):
    """GPU top-k and cache; unmodified HF scoring and finalization on CPU."""

    def __init__(self, *, device, **kw):
        if torch.device(device).type != "cuda" or kw["num_beams"] != BEAMS or kw.get("num_beam_groups", 1) != 1:
            raise ValueError("bulk probe supports the single-GPU beam-4 evaluator only")
        super().__init__(device=torch.device("cpu"), **kw)
        self.target = device
        self.special = None

    def _cpu_args(self, kw):
        if kw.get("beam_indices") is not None:
            raise ValueError("bulk probe does not export HF beam_indices")
        if self.special is None:
            self.special = {k: kw[k].cpu() for k in ("pad_token_id", "eos_token_id")}
        return kw | self.special

    def _to_gpu(self, output):
        return {k: v.to(self.target) if v is not None else None for k, v in output.items()}

    def process(self, input_ids, next_scores, next_tokens, next_indices, **kw):
        args = (input_ids, next_scores, next_tokens, next_indices)
        return self._to_gpu(super().process(*(x.cpu() for x in args), **self._cpu_args(kw)))

    def finalize(self, input_ids, final_beam_scores, final_beam_tokens, final_beam_indices, **kw):
        args = (input_ids, final_beam_scores, final_beam_tokens, final_beam_indices)
        return self._to_gpu(super().finalize(*(x.cpu() for x in args), **self._cpu_args(kw)))


STATS = Counter()
ALIGN = 8


def _pack(tensors):
    parts, layout, off = [], [], 0
    for t in tensors:
        b = t.contiguous().reshape(-1).view(torch.uint8)
        pad = (-b.numel()) % ALIGN
        parts.append(b)
        if pad:
            parts.append(b.new_zeros(pad))
        layout.append((off, b.numel(), t.dtype, tuple(t.shape)))
        off += b.numel() + pad
    return torch.cat(parts), layout


def _unpack(buf, layout):
    return [buf[o:o + n].view(dtype).reshape(shape) for o, n, dtype, shape in layout]


class PackedBulkBeamScorer(BulkBeamScorer):
    def process(self, input_ids, next_scores, next_tokens, next_indices, **kw):
        s = host_shadow.ACTIVE
        if s is None or s.ids is None or tuple(s.ids.shape) != tuple(input_ids.shape):
            STATS["fallback"] += 1
            return super().process(input_ids, next_scores, next_tokens, next_indices, **kw)
        if s.check:
            s.verify("scorer_input_ids", torch.equal(input_ids.cpu(), s.ids))
        buf, layout = _pack((next_scores, next_tokens, next_indices))
        scores, tokens, indices = _unpack(buf.cpu(), layout)  # the step's one sync
        out = BeamSearchScorer.process(self, s.ids, scores, tokens, indices, **self._cpu_args(kw))
        s.advance_ids(out["next_beam_indices"], out["next_beam_tokens"])
        keys = [k for k, v in out.items() if v is not None]
        host, layout = _pack([out[k] for k in keys])
        dev = _unpack(host.pin_memory().to(self.target, non_blocking=True), layout)
        STATS["packed"] += 1
        result = {k: None for k in out}  # BulkBeamScorer._to_gpu also returns a plain dict
        result.update(zip(keys, dev))
        return result
