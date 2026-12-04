"""The OCFDA fast path must be bitwise identical to the exact path."""

import torch

from fine_tuning.graft.ocfda import OCFDALinear


def _pair(projection, in_features=8, out_features=8, support=(1, 3, 5)):
    base = torch.nn.Linear(in_features, out_features, bias=False)
    exact = OCFDALinear(base, projection, support, fast_path=False)
    fast = OCFDALinear(base, projection, support, fast_path=True)
    generator = torch.Generator().manual_seed(17)
    with torch.no_grad():
        delta = torch.randn(exact.graft_delta.shape, generator=generator)
        exact.graft_delta.copy_(delta)
        fast.graft_delta.copy_(delta)
    return exact, fast


def test_fast_path_matches_exact_forward_and_backward():
    for projection in ("gate_proj", "up_proj", "down_proj"):
        exact, fast = _pair(projection)
        probe = torch.randn(2, 3, 8, generator=torch.Generator().manual_seed(23))
        exact.zero_grad(set_to_none=True)
        fast.zero_grad(set_to_none=True)
        exact_out = exact(probe)
        fast_out = fast(probe)
        assert torch.equal(exact_out, fast_out), projection
        exact_out.sum().backward()
        fast_out.sum().backward()
        assert torch.equal(exact.graft_delta.grad, fast.graft_delta.grad), projection
        assert exact.weight.grad is None and fast.weight.grad is None
