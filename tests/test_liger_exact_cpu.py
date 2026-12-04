"""CPU logic tests for fine_tuning.liger_exact (tolerance-based; the bitwise gates run on the GPU)."""

import pytest
import torch
import torch.nn.functional as F

from fine_tuning.gperf import liger_exact as LE

B, T, H, V = 3, 7, 16, 50


def _case(seed=0, ignore_first=True, all_ignored_row=None):
    g = torch.Generator().manual_seed(seed)
    hidden = torch.randn(B, T, H, generator=g)
    weight = torch.randn(V, H, generator=g) * 0.3
    labels = torch.randint(0, V, (B, T), generator=g)
    if ignore_first:
        labels[:, :2] = -100
    if all_ignored_row is not None:
        labels[all_ignored_row] = -100
    return hidden, weight, labels


def _hf(hidden, weight, labels, num_items, scale=1.0):
    from transformers.loss.loss_utils import ForCausalLMLoss

    h = hidden.clone().requires_grad_(True)
    loss = ForCausalLMLoss(F.linear(h, weight), labels, V, num_items_in_batch=num_items) * scale
    loss.backward()
    return loss.detach(), h.grad


def _exact(hidden, weight, labels, num_items, rows, scale=1.0):
    h = hidden.clone().requires_grad_(True)
    one = torch.ones(())
    if num_items is None:
        loss = LE.ExactChunkedCE.apply(h, weight, labels, LE.REDUCTION_MEAN, one, rows)
    else:
        loss = LE.ExactChunkedCE.apply(h, weight, labels, LE.REDUCTION_SUM, one / num_items, rows) / num_items
    loss = loss * scale
    loss.backward()
    return loss.detach(), h.grad


@pytest.mark.parametrize("rows", [1, T - 1, 2 * (T - 1), B * (T - 1)])
@pytest.mark.parametrize("mode", ["sum", "mean"])
def test_matches_hf_loss_and_grad(rows, mode):
    hidden, weight, labels = _case(all_ignored_row=1)
    n = int((labels != -100).sum()) if mode == "sum" else None
    LE.STATS.clear()
    l_hf, g_hf = _hf(hidden, weight, labels, n)
    l_ex, g_ex = _exact(hidden, weight, labels, n, rows)
    torch.testing.assert_close(l_ex, l_hf, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(g_ex, g_hf, rtol=1e-5, atol=1e-7)
    assert torch.equal(g_ex[:, -1], torch.zeros_like(g_ex[:, -1]))
    assert torch.equal(g_ex[1], torch.zeros_like(g_ex[1]))  # fully ignored sequence
    assert LE.STATS["backward_precomputed"] == 1 and LE.STATS["backward_recomputed"] == 0


@pytest.mark.parametrize("mode", ["sum", "mean"])
def test_other_upstream_gradient_recomputes_exactly(mode):
    hidden, weight, labels = _case(seed=1)
    n = int((labels != -100).sum()) if mode == "sum" else None
    LE.STATS.clear()
    l_hf, g_hf = _hf(hidden, weight, labels, n, scale=0.37)
    l_ex, g_ex = _exact(hidden, weight, labels, n, rows=4, scale=0.37)
    torch.testing.assert_close(l_ex, l_hf, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(g_ex, g_hf, rtol=1e-5, atol=1e-7)
    assert LE.STATS["backward_recomputed"] == 1 and LE.STATS["backward_precomputed"] == 0


def test_no_grad_input_skips_gradient_buffers():
    hidden, weight, labels = _case(seed=2)
    n = int((labels != -100).sum())
    with torch.no_grad():
        loss = LE.ExactChunkedCE.apply(hidden, weight, labels, LE.REDUCTION_SUM, torch.ones(()) / n, 5) / n
    torch.testing.assert_close(loss, _hf(hidden, weight, labels, n)[0], rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("rows", [1, T - 1, B * (T - 1)])
def test_gemms_run_at_eager_full_shape(rows, monkeypatch):
    """The parity fix: exactly one forward [B*T, H] x [H, V] and one backward [B*T, V] x [V, H] GEMM, whatever the CE
    chunking (row-chunked GEMMs select other cuBLAS kernels than eager's; LIGER_PROMOTION.md)."""
    real, shapes = torch.mm, []
    monkeypatch.setattr(torch, "mm", lambda a, b, **k: shapes.append((tuple(a.shape), tuple(b.shape))) or real(a, b, **k))
    hidden, weight, labels = _case(seed=3)
    n = int((labels != -100).sum())
    _exact(hidden, weight, labels, n, rows)
    assert shapes == [((B * T, H), (H, V)), ((B * T, V), (V, H))]


@pytest.mark.parametrize("bad", [-5, V])
def test_invalid_label_raises_like_eager(bad):
    hidden, weight, labels = _case(seed=4)
    labels[1, 4] = bad
    with pytest.raises(IndexError):
        _hf(hidden, weight, labels, 10)
    with pytest.raises(ValueError, match="labels must be in"):
        _exact(hidden, weight, labels, 10, 5)


def test_chunk_rule_matches_liger():
    assert LE.chunk_rows(4080, 2048, 128256, 8) == 512
    assert LE.chunk_rows(10, 2048, 128256, 8) == 2
    assert LE.chunk_rows(3, 16, 50, 8) == 3
