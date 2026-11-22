"""Prep-hoist block (G-PERF, opt-in; ported from the validated Rung 3 component r3_prep.py ca2b2d0a...):
decision-independent next-step preparation computed before the beam decision.

Producer: right after _update_model_kwargs_for_generation (forward t enqueued, beam decision not yet made), compute
for step t+1 with the unmodified HF code paths and identical inputs:
  position_ids  literal prepare_inputs_for_generation steps 4/5 (cumsum - 1, masked_fill_, [:, -1:], clone)
  causal mask   model.model._update_causal_mask(mask_{t+1}, placeholder, cache_position_{t+1}, cache, False)
  cos, sin      model.model.rotary_emb(placeholder, position_ids)
The placeholder is an empty [rows, 1, 0] tensor of the model dtype: both functions read only its dtype, device and
leading shape. Their host work then overlaps forward t's queued GPU tail instead of running after the decision.
Consumers in forward t+1 take a precomputed value only for the exact objects it was made from (mask,
cache_position, cache; the position_ids clone prepare_inputs returns); anything else runs the original. Consume
once; cleared at every producer call and at scope exit, so nothing outlives a step or a generate call.
Lifecycle per generate: computed = forwards, used = decode forwards, discarded = 1 (the final step's prep).
check=True recomputes every consumed value with the original call and requires bitwise equality.
"""

from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache

FINGERPRINTS = {  # compat.source_sha of the library functions this block calls out of their usual order
    "LlamaModel._update_causal_mask": "fe6a6eeba995055e3af2180c086f135de1373f1b9566731732a7eb8aa4b8c5fb",
    "LlamaRotaryEmbedding.forward": "71ce98b50b0450a1ee0beebf97b62a1aa2f5f888d0f3f1118ed6e0aca3e1a682",
}
_CACHE = {}


def mismatches():
    """Names whose installed source differs from the validated one (computed once per process)."""
    if "m" not in _CACHE:
        from transformers.models.llama.modeling_llama import LlamaModel, LlamaRotaryEmbedding

        from .compat import source_sha

        targets = {"LlamaModel._update_causal_mask": LlamaModel._update_causal_mask,
                   "LlamaRotaryEmbedding.forward": LlamaRotaryEmbedding.forward}
        bad = []
        for name, fn in targets.items():
            try:
                if source_sha(fn) != FINGERPRINTS[name]:
                    bad.append(name)
            except (OSError, TypeError):
                bad.append(name)
        _CACHE["m"] = tuple(bad)
    return _CACHE["m"]


class Prep:
    def __init__(self, model, check=False):
        self.model, self.check = model, check
        self.pending = None
        self.stats = Counter()

    def _same(self, a, b):
        if a is None or b is None:
            return a is None and b is None
        if isinstance(a, tuple):
            return all(self._same(x, y) for x, y in zip(a, b, strict=True))
        return a.dtype == b.dtype and a.shape == b.shape and a.stride() == b.stride() and torch.equal(a, b)

    def _verify(self, name, ok):
        self.stats["verified:" + name] += 1
        if not ok:
            raise AssertionError(f"precomputed {name} differs from the original")

    @contextmanager
    def scope(self):
        """Enter after host_shadow.scope (it wraps host_shadow's update and prepare)."""
        model, inner = self.model, self.model.model
        prev_update = model._update_model_kwargs_for_generation
        prev_prepare = model.prepare_inputs_for_generation
        orig_ucm = inner._update_causal_mask
        orig_rot = inner.rotary_emb.forward

        def update(outputs, model_kwargs, *a, **kw):
            out = prev_update(outputs, model_kwargs, *a, **kw)
            if self.pending is not None:
                self.stats["discarded"] += 1
            self.pending = None
            self.stats["update_calls"] += 1
            m, cp, pkv = out.get("attention_mask"), out.get("cache_position"), out.get("past_key_values")
            if not (isinstance(m, torch.Tensor) and m.ndim == 2 and isinstance(cp, torch.Tensor)
                    and type(pkv) is DynamicCache and out.get("use_cache", True) and kw.get("num_new_tokens", 1) == 1
                    and not model.config.is_encoder_decoder):
                self.stats["not_prepared"] += 1
                return out
            pos = m.long().cumsum(-1) - 1                       # prepare_inputs step 4 (literal)
            pos.masked_fill_(m == 0, 1)
            pos = pos[:, -1:].clone(memory_format=torch.contiguous_format)  # step 5 with current_input_length 1
            ph = torch.empty((m.shape[0], 1, 0), dtype=model.dtype, device=m.device)
            self.pending = {"mask": m, "cp": cp, "pkv": pkv, "pos": pos, "causal": orig_ucm(m, ph, cp, pkv, False),
                            "cs": orig_rot(ph, pos), "rows": m.shape[0], "pos_clone": None}
            self.stats["computed"] += 1
            return out

        def prepare(input_ids, **kwargs):  # the name "kwargs" matters: HF's _validate_model_kwargs inspects it
            p = self.pending
            if (p is not None and kwargs.get("attention_mask") is p["mask"] and kwargs.get("cache_position") is p["cp"]
                    and kwargs.get("past_key_values") is p["pkv"] and kwargs.get("position_ids") is None):
                out = prev_prepare(input_ids, **{**kwargs, "position_ids": p["pos"]})
                if self.check:
                    self._verify("position_ids", self._same(out["position_ids"], prev_prepare(input_ids, **kwargs)["position_ids"]))
                p["pos_clone"] = out.get("position_ids")
                self.stats["prepare_used"] += 1
                return out
            self.stats["prepare_original"] += 1
            return prev_prepare(input_ids, **kwargs)

        def ucm(attention_mask, input_tensor, cache_position, past_key_values, output_attentions):
            p = self.pending
            if (p is not None and attention_mask is p["mask"] and cache_position is p["cp"]
                    and past_key_values is p["pkv"] and not output_attentions
                    and tuple(input_tensor.shape[:2]) == (p["rows"], 1) and input_tensor.dtype == model.dtype
                    and input_tensor.device == attention_mask.device):
                if self.check:
                    self._verify("causal_mask", self._same(
                        p["causal"], orig_ucm(attention_mask, input_tensor, cache_position, past_key_values, False)))
                self.stats["mask_used"] += 1
                return p["causal"]
            self.stats["mask_original"] += 1
            return orig_ucm(attention_mask, input_tensor, cache_position, past_key_values, output_attentions)

        def rot(x, position_ids):
            p = self.pending
            if p is not None and p["pos_clone"] is not None and position_ids is p["pos_clone"] and x.dtype == model.dtype:
                if self.check:
                    self._verify("cos_sin", self._same(p["cs"], orig_rot(x, position_ids)))
                self.pending = None  # fully consumed (rotary runs after the causal mask in LlamaModel.forward)
                self.stats["rotary_used"] += 1
                return p["cs"]
            self.stats["rotary_original"] += 1
            return orig_rot(x, position_ids)

        with ExitStack() as st:
            st.enter_context(patch.object(model, "_update_model_kwargs_for_generation", update))
            st.enter_context(patch.object(model, "prepare_inputs_for_generation", prepare))
            st.enter_context(patch.object(inner, "_update_causal_mask", ucm))
            st.enter_context(patch.object(inner.rotary_emb, "forward", rot))
            try:
                yield self.stats
            finally:
                if self.pending is not None:
                    self.stats["discarded"] += 1
                self.pending = None
