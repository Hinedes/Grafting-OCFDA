"""GPerfDecoder: assembles the independent G-PERF blocks around HF generate for one supported request.

Not a decoder of its own: the forward, cache and beam logic are the unmodified HF 4.48.3 / OCFDA code paths,
with each block installed as a reversible scope that keeps its own contract, state guard and eager fallback.
Requests outside compat's validated envelope run the plain reference path (counted in stats). One G-PERF generation
at a time per process (exclusive(); a concurrent or nested one raises), in a dedicated single-threaded evaluator.

Per supported request: segmented decoder-layer graphs for the request's row count (captured once, inside the Graft
column-write scope, into one owned-output shared pool per bank), grouped-query decode SDPA, host shadow + packed
scorer (one sync per step), lazy fused K/V reorder/append, and (prep=True, the default inside this opt-in backend)
decision-independent next-step preparation hoisted before the beam decision. Exact dispatch accounting is recorded
for every run and, with strict=True, enforced.
"""

from collections import Counter
from contextlib import ExitStack, contextmanager
import threading
from unittest.mock import patch

import torch
from transformers.generation import utils as generation_utils

from . import (compat, graft_colwrite, graph_pool, grouped_sdpa, host_shadow, kv_fused, prep_hoist, process, scorer,
               segmented)
from .lifecycle import outside_view

_EXCLUSIVE = threading.Lock()


def decoder_for(model, **kw):
    """The model's decoder, stored on the model itself: the model <-> decoder cycle is collectable with the model
    (a global cache keyed by the model would keep it alive). Different options for an existing decoder are refused.

    Captured graphs read the parameter/buffer addresses they were captured against. In-place updates (optimizer
    steps, load_state_dict's copy_) keep them valid and the decoder is reused; any storage replacement (p.data = ...,
    .to(), re-materialization) changes the layout, so the old decoder and its pools are dropped and the next
    generation recaptures (stats["recaptures"])."""
    from .lifecycle import storage_layout

    old = getattr(model, "_gperf_decoder", None)
    if old is not None and kw and kw != old.options:
        raise ValueError(f"decoder_for: options {kw} differ from the existing decoder's {old.options}")
    layout = storage_layout(model)
    if old is not None and old.layout == layout:
        return old
    opts = kw if old is None else old.options
    dec = GPerfDecoder(model, **opts)
    dec.options, dec.layout = dict(opts), layout
    if old is not None:  # storage replaced: drop the stale graphs and their pools before the next capture
        dec.stats.update(old.stats)
        dec.stats["recaptures"] += 1
        model._gperf_decoder = old = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    model._gperf_decoder = dec
    return dec


@contextmanager
def exclusive():
    """The blocks patch process-global HF/OCFDA code paths for the duration of a generation, so two G-PERF
    generations may never overlap in one process (threads or nesting): the second one fails fast."""
    if not _EXCLUSIVE.acquire(blocking=False):
        raise RuntimeError("concurrent or nested G-PERF generation in one process is not supported")
    try:
        yield
    finally:
        _EXCLUSIVE.release()


class GPerfDecoder:
    def __init__(self, model, check=False, strict=False, prep=True):
        self.model = model
        self.check = check      # blocks' check modes (host shadow, fused K/V, prep): verify every step; slower
        self.strict = strict    # raise if the dispatch accounting of a run deviates
        self.prep = prep        # prep_hoist block; off keeps preparation in the beam loop
        self.seg = None
        self.pools = {}
        self.captures = {}
        self.stats = Counter()
        self.last_run = None

    def unsupported_reason(self, inputs, num_beams, max_new_tokens):
        return compat.environment_reason() or compat.request_reason(self.model, inputs, num_beams, max_new_tokens)

    @torch.no_grad()
    def _capture(self, inputs, tokenizer, num_beams, rows, run_generation):
        if self.seg is None:
            self.seg = segmented.SegmentedDecode(self.model, capture_stream=torch.cuda.Stream())
        with graft_colwrite.scope():
            examples = segmented.decode_examples(self.model, tokenizer, inputs, run_generation, num_beams)
            pool = graph_pool.SharedPool()
            self.captures[rows] = self.seg.capture(examples, graph_factory=pool)
        self.pools[rows] = pool

    def generate(self, inputs, tokenizer, num_beams, max_new_tokens, run_generation, scorer_hook=None):
        # Held for the decision and for either path: a fallback must not run (or judge the envelope) while another
        # G-PERF generation has the process-global patches installed.
        with exclusive():
            reason = self.unsupported_reason(inputs, num_beams, max_new_tokens)
            if reason is not None:
                self.stats["reference:" + reason] += 1
                self.last_run = {"path": "reference", "reason": reason}
                # the prepared forward and the process settings an explicit reference request runs under
                with outside_view(self.model), process.reference_settings():
                    return run_generation(self.model, inputs, tokenizer, num_beams, max_new_tokens)
            return self._generate(inputs, tokenizer, num_beams, max_new_tokens, run_generation, scorer_hook)

    def _generate(self, inputs, tokenizer, num_beams, max_new_tokens, run_generation, scorer_hook):
        rows = inputs["input_ids"].shape[0] * num_beams
        if self.seg is None or rows not in self.seg.graphs:
            self._capture(inputs, tokenizer, num_beams, rows, run_generation)
        cls = scorer.PackedBulkBeamScorer if scorer_hook is None else scorer_hook(scorer.PackedBulkBeamScorer)
        replays0 = self.seg.replays(rows)
        fb0 = Counter(self.seg.fallbacks)
        kv0, gc0, pk0 = Counter(kv_fused.STATS), Counter(graft_colwrite.STATS), Counter(scorer.STATS)
        grouped_sdpa.reset()
        prep = None
        if self.prep and not prep_hoist.mismatches():
            prep = prep_hoist.Prep(self.model, check=self.check)
        elif self.prep:
            self.stats["prep_off:source_changed"] += 1
        with ExitStack() as st:
            sh = st.enter_context(host_shadow.scope(self.model, check=self.check))
            if prep is not None:  # after host_shadow: it wraps host_shadow's update and prepare
                st.enter_context(prep.scope())
            st.enter_context(kv_fused.scope(self.model, check=self.check))
            st.enter_context(graft_colwrite.scope())
            st.enter_context(grouped_sdpa.scope())
            st.enter_context(self.seg.scope(rows=(rows,)))
            st.enter_context(patch.object(generation_utils, "BeamSearchScorer", cls))
            out = run_generation(self.model, inputs, tokenizer, num_beams, max_new_tokens)
        it = (scorer.STATS - pk0)["packed"]
        layers = len(self.seg.layers)
        run = {
            "path": "gperf", "rows": rows, "iterations": it,
            "t4_replays": self.seg.replays(rows) - replays0,
            "t4_fallbacks": dict(Counter(self.seg.fallbacks) - fb0),
            "t5": dict(grouped_sdpa.STATS),
            "shadow_used": dict(sh["used"]), "shadow_fallbacks": dict(sh["fallbacks"]),
            "shadow_verified": dict(sh["verified"]),
            "scorer": dict(Counter(scorer.STATS) - pk0),
            "kv": dict(Counter(kv_fused.STATS) - kv0),
            "graft": dict(Counter(graft_colwrite.STATS) - gc0),
            "prep": None if prep is None else dict(prep.stats),
        }
        want = {"t4_replays": layers * (it - 1), "t4_fallbacks": {"not_decode": layers},
                "t5": {"calls": layers * it, "grouped": layers * (it - 1)},
                "shadow_fallbacks": {}, "scorer": {"packed": it},
                "graft": {"kernel": 2 * layers}}
        kv_want = {"deferred": it, "fused": layers * (it - 1), "materialized_layers": layers}
        if self.check:
            kv_want["verified"] = layers * (it - 1)
        stop = run["shadow_used"].get("stopping")
        shadow_want = {"prepare_ge": it, "mask_check": it, "stopping": stop}
        prep_ok = prep is None
        if prep is not None:
            # computed = forwards (it), used = decode forwards (it - 1), the final step's prep is discarded; the
            # producer's own mask build adds one shadow mask check, and check mode re-runs the originals once more.
            extra = it - 1 if self.check else 0
            shadow_want.update(prepare_ge=it + extra, mask_check=it + 1 + extra)
            prep_want = {"update_calls": it, "computed": it, "prepare_used": it - 1, "mask_used": it - 1,
                         "rotary_used": it - 1, "discarded": 1, "prepare_original": 1, "mask_original": 1,
                         "rotary_original": 1}
            if self.check:
                prep_want.update({"verified:position_ids": it - 1, "verified:causal_mask": it - 1,
                                  "verified:cos_sin": it - 1})
            prep_ok = run["prep"] == prep_want
        run["accounting_ok"] = (it > 0 and all(run[k] == v for k, v in want.items()) and run["kv"] == kv_want
                                and stop in (it, it - 1) and prep_ok and run["shadow_used"] == shadow_want)
        self.stats["gperf"] += 1
        self.stats["accounting_ok" if run["accounting_ok"] else "accounting_deviation"] += 1
        self.last_run = run
        if self.strict and not run["accounting_ok"]:
            raise AssertionError(f"G-PERF dispatch accounting deviated: {run}")
        return out
