"""G-PERF: an opt-in decode backend for the exact-answer evaluator (the default stays "reference").

Each module is one independently tested block with its own contract, state guard and eager fallback:
  segmented     T4  segmented decoder-layer CUDA graphs (SEG1 / eager cache+attention / SEG2)
  graph_pool        owned-output shared graph memory pool for a segmented bank
  grouped_sdpa  T5  zero-copy grouped-query decode SDPA
  host_shadow       host shadows of the beam loop's integer bookkeeping (+ hf_prepare_shadow)
  scorer            bulk and packed beam scorers (one device->host transfer per step)
  kv_fused          lazy beam reorder fused into the next K/V append
  graft_colwrite    OCFDA gate/up correction with the deterministic scatter_ replaced by an exact column write
  prep_hoist        decision-independent next-step preparation (position ids, causal mask, rotary) before the beam
                    decision
  training          TRAIN loss heads: exact chunked in the validated envelope, eager outside, Liger on request
Glue (no optimization of its own):
  process       scoped evaluator-process settings (1 CPU intra-op thread, fill_uninitialized_memory off)
  compat        validated-environment and request checks; anything else takes the reference path
  backend       GPerfDecoder: assembles the blocks around HF generate for one supported request
"""
