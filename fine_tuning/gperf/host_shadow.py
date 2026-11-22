"""Host-shadow block (G-PERF, opt-in; ported from the validated Pass-2 host_shadow.py cb1d0ecc...): host-side shadows of the beam loop's integer bookkeeping, to remove decision-free syncs.

Shadows (CPU tensors / ints, updated with the same integer operations HF performs on the device):
  input_ids       initialised once per generate; advanced by the scorer from its own CPU beam decisions
  attention_mask  initialised once; extended with a column of ones in _update_model_kwargs_for_generation
  cache_position  last value; initial = prompt length - 1 for a fresh cache, then +1 per step
Consumers (each calls the unmodified HF function on the shadow; any tensor the shadow does not track exactly,
by object identity or shape, takes the original device path and the reason is counted):
  prepare_inputs_for_generation Exception-3 test   (literal copy in hf_prepare_shadow.py, one expression)
  AttentionMaskConverter._ignore_causal_mask_sdpa  (pure function of the 2-D mask)
  StoppingCriteriaList.__call__                     (MaxLength / EOS criteria on CPU input_ids)
  PackedBulkBeamScorer.process                      (CPU scoring already; now reads the input_ids shadow)
check=True compares every shadow use with the device value (syncs; parity runs only).
"""

from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from transformers.generation.stopping_criteria import StoppingCriteriaList
from transformers.generation.utils import GenerationMixin
from transformers.modeling_attn_mask_utils import AttentionMaskConverter

from . import hf_prepare_shadow

ACTIVE = None  # the Shadow of the running generate call, or None


class Shadow:
    def __init__(self, check):
        self.check = check
        self.ids = self.mask = self.mask_ref = self.cache_ref = None
        self.cache_last = None
        self.used, self.fallbacks, self.verified = Counter(), Counter(), Counter()

    def verify(self, name, ok):
        self.verified[name] += 1
        if not ok:
            raise AssertionError(f"host shadow diverged: {name}")

    def advance_ids(self, beam_idx, tokens):
        """Mirror of HF: input_ids = torch.cat([input_ids[beam_idx, :], beam_next_tokens.unsqueeze(-1)], dim=-1)."""
        self.ids = torch.cat([self.ids[beam_idx, :], tokens.unsqueeze(-1)], dim=-1)


ORIGINAL_STOP = StoppingCriteriaList.__call__
ORIGINAL_IGNORE = AttentionMaskConverter._ignore_causal_mask_sdpa


def _stop(self, input_ids, scores, **kwargs):
    s = ACTIVE
    if s is not None and s.ids is not None and input_ids.is_cuda and tuple(input_ids.shape) == tuple(s.ids.shape):
        if s.check:
            s.verify("stopping_input_ids", torch.equal(input_ids.cpu(), s.ids))
        s.used["stopping"] += 1
        return ORIGINAL_STOP(self, s.ids, scores, **kwargs)
    if s is not None:
        s.fallbacks["stopping"] += 1
    return ORIGINAL_STOP(self, input_ids, scores, **kwargs)


def _ignore(attention_mask, *args, **kwargs):
    s = ACTIVE
    if s is not None and attention_mask is not None and attention_mask is s.mask_ref:
        if s.check:
            s.verify("attention_mask", torch.equal(attention_mask.cpu(), s.mask))
        s.used["mask_check"] += 1
        return ORIGINAL_IGNORE(s.mask, *args, **kwargs)
    if s is not None:
        s.fallbacks["mask_check"] += 1
    return ORIGINAL_IGNORE(attention_mask, *args, **kwargs)


def _ge(cache_position, input_ids):
    s = ACTIVE
    if s is not None and cache_position is s.cache_ref and s.cache_last is not None:
        if s.check:
            s.verify("cache_position", int(cache_position[-1]) == s.cache_last)
        s.used["prepare_ge"] += 1
        return s.cache_last >= input_ids.shape[1]
    if s is not None:
        s.fallbacks["prepare_ge"] += 1
    return bool(cache_position[-1] >= input_ids.shape[1])


@contextmanager
def scope(model, check=False):
    """Install the shadows for generate calls on this model. Enter outside probe_decode.chunk_run."""
    if type(model).prepare_inputs_for_generation is not GenerationMixin.prepare_inputs_for_generation:
        raise ValueError("model overrides prepare_inputs_for_generation; the literal copy would not apply")
    stats = {"generates": 0, "used": Counter(), "fallbacks": Counter(), "verified": Counter()}
    search, initial, update = model._beam_search, model._get_initial_cache_position, \
        model._update_model_kwargs_for_generation

    def beam_search(*a, **kw):
        global ACTIVE
        if ACTIVE is not None:
            raise RuntimeError("nested generate")
        s = Shadow(check)
        input_ids = a[0] if a else kw["input_ids"]
        mask = kw.get("attention_mask")
        s.ids = input_ids.cpu()  # once per generate
        if mask is not None and mask.ndim == 2:
            s.mask, s.mask_ref = mask.cpu(), mask
        ACTIVE = s
        try:
            return search(*a, **kw)
        finally:
            ACTIVE = None
            stats["generates"] += 1
            for k in ("used", "fallbacks", "verified"):
                stats[k].update(getattr(s, k))

    def get_initial(input_ids, model_kwargs):
        out = initial(input_ids, model_kwargs)
        s = ACTIVE
        cache = out.get("past_key_values")
        if s is not None and "inputs_embeds" not in out and (cache is None or cache.get_seq_length() == 0):
            s.cache_ref, s.cache_last = out["cache_position"], input_ids.shape[1] - 1
        return out

    def update_kwargs(outputs, model_kwargs, *a, **kw):
        out = update(outputs, model_kwargs, *a, **kw)
        s = ACTIVE
        if s is not None:
            m = out.get("attention_mask")
            if s.mask is not None and m is not None:
                s.mask = torch.cat([s.mask, s.mask.new_ones((s.mask.shape[0], 1))], dim=-1)
                s.mask_ref = m
            if s.cache_last is not None and out.get("use_cache", True):
                s.cache_last, s.cache_ref = s.cache_last + kw.get("num_new_tokens", 1), out["cache_position"]
        return out

    with ExitStack() as st:
        st.enter_context(patch.object(model, "_beam_search", beam_search))
        st.enter_context(patch.object(model, "_get_initial_cache_position", get_initial))
        st.enter_context(patch.object(model, "_update_model_kwargs_for_generation", update_kwargs))
        st.enter_context(patch.object(model, "prepare_inputs_for_generation",
                                      hf_prepare_shadow.prepare_inputs_for_generation_shadow.__get__(model)))
        st.enter_context(patch.object(hf_prepare_shadow, "SHADOW_GE", _ge))
        st.enter_context(patch.object(StoppingCriteriaList, "__call__", _stop))
        st.enter_context(patch.object(AttentionMaskConverter, "_ignore_causal_mask_sdpa", staticmethod(_ignore)))
        yield stats
