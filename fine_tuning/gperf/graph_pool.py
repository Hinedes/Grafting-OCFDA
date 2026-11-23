"""Graph-pool block (G-PERF, opt-in): one shared CUDA Graph memory pool per segmented bank, with OWNED outputs.

Ported from the validated Pass-3 segmented_pool.py (8d1e478f...), with the pool passed explicitly instead of
patching torch.cuda.graph at capture time.

Contract: all graphs of one bank draw intermediates from ONE private pool (Stage A: each graph's own pool
reserved 26 MiB to hold 0.25 MiB). Each graph writes its outputs, inside the graph, into buffers allocated
OUTSIDE the pool before capture (same shape, strides, dtype; exact copy), so outputs stay owned by their graph
under any replay order. Plain sharing (outputs left in the pool) is NOT safe: a later-captured graph can place its
outputs in memory an earlier-captured graph frees for intermediates, so replaying the earlier graph overwrites them;
tests/test_gperf_gpu.py keeps that variant as a negative control. pool=None gives the graph a private pool.
"""

import torch


class OwnedGraph:
    """One captured function: static inputs, side-stream warm-up, outputs owned outside the pool (interface: static,
    out, replays, __call__). Each capture side stream gets its own cuBLAS workspace (CUBLAS_WORKSPACE_CONFIG), which
    the graph keeps referencing; capture_stream shares one stream (one workspace) across graphs, which is safe because
    replays are serialized on the replay stream."""

    def __init__(self, fn, examples, stream, capture_stream=None, pool=None):
        self.static = [t.clone() for t in examples]
        warm = capture_stream if capture_stream is not None else torch.cuda.Stream(device=examples[0].device)
        warm.wait_stream(stream)
        with torch.cuda.stream(warm):
            for _ in range(3):
                res = fn(*self.static)
        stream.wait_stream(warm)
        multi = isinstance(res, tuple)
        self.graph = torch.cuda.CUDAGraph()
        res = res if multi else (res,)
        buffers = tuple(torch.empty_like(r) for r in res)  # regular pool, preserve_format strides
        torch.cuda.synchronize()
        with torch.cuda.graph(self.graph, pool=pool, stream=warm):
            r2 = fn(*self.static)
            for o, x in zip(buffers, r2 if multi else (r2,), strict=True):
                o.copy_(x)
        self.out = buffers if multi else buffers[0]
        self.replays = 0

    def __call__(self, *args):
        for s, a in zip(self.static, args, strict=True):
            s.copy_(a)
        self.graph.replay()
        self.replays += 1
        return self.out


class SharedPool:
    """graph_factory for SegmentedDecode.capture: one pool per instance (use one instance per bank)."""

    def __init__(self):
        self.handle = torch.cuda.graph_pool_handle()

    def __call__(self, fn, examples, stream, capture_stream=None):
        return OwnedGraph(fn, examples, stream, capture_stream, pool=self.handle)
