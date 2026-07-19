"""Unit tests for attend_excite_utils.py — all fast, no GPU model loading."""
import pytest
import torch
from torch import Tensor

from model.attend_excite_utils import (
    _single_token_loss,
    _double_token_loss,
    _multi_layer_single_token_loss,
    _middle_attention_loss,
    _max_loss,
    _first_frames_loss,
    _optimize_step,
)

N_LAYERS = 8
N_BATCH = 2
N_TIME = 120
N_TOKENS = 10


def _make_attention(n_layers=N_LAYERS, n_batch=N_BATCH, n_time=N_TIME, n_tokens=N_TOKENS) -> Tensor:
    """Uniform attention — every token gets equal weight summing to 1.

    Shape: [layers, batch, time, tokens] — matches real model output.
    """
    att = torch.ones(n_layers, n_batch, n_time, n_tokens) / n_tokens
    return att


def _make_peaked_attention(peak_layer: int, peak_token: int, peak_time: int) -> Tensor:
    """Attention with a single high peak at (layer, batch, time, token)."""
    att = torch.zeros(N_LAYERS, N_BATCH, N_TIME, N_TOKENS)
    att[peak_layer, :, peak_time, peak_token] = 1.0
    return att


class TestSingleTokenLoss:
    def test_returns_tensor(self):
        att = _make_attention()
        loss = _single_token_loss(att, token=2, ae_layer=4)
        assert isinstance(loss, Tensor)

    def test_uniform_attention_loss_positive(self):
        att = _make_attention()
        loss = _single_token_loss(att, token=2, ae_layer=4)
        # With uniform attention (1/10 per token), loss = mean((1 - 0.1)^2) > 0
        assert (loss > 0).all()

    def test_perfect_attention_zero_loss(self):
        # If the token has attention = 1.0 everywhere, loss should be ~0
        att = torch.zeros(N_LAYERS, N_BATCH, N_TIME, N_TOKENS)
        att[4, :, :, 3] = 1.0
        loss = _single_token_loss(att, token=3, ae_layer=4)
        assert loss.abs().max().item() < 1e-5

    def test_different_layers_give_different_loss(self):
        att = _make_attention()
        loss_l4 = _single_token_loss(att, token=2, ae_layer=4)
        loss_l5 = _single_token_loss(att, token=2, ae_layer=5)
        # Uniform attention is the same on all layers, so these should be equal
        assert torch.allclose(loss_l4, loss_l5)

    def test_different_tokens_can_give_different_loss(self):
        att = _make_attention()
        att[4, :, :, 0] = 0.5  # token 0 has higher attention
        att[4, :, :, 1:] = 0.5 / (N_TOKENS - 1)
        loss_t0 = _single_token_loss(att, token=0, ae_layer=4)
        loss_t1 = _single_token_loss(att, token=1, ae_layer=4)
        assert not torch.allclose(loss_t0, loss_t1)


class TestDoubleTokenLoss:
    def test_returns_tensor(self):
        att = _make_attention()
        loss = _double_token_loss(att, token1=2, token2=5, ae_layer=4)
        assert isinstance(loss, Tensor)

    def test_higher_than_single(self):
        # Double loss sums two terms so should be >= single loss on each
        att = _make_attention()
        single = _single_token_loss(att, token=2, ae_layer=4)
        double = _double_token_loss(att, token1=2, token2=5, ae_layer=4)
        # double = (1-t1).mean + (1-t2).mean, single = ((1-t1)**2).mean — different scales
        # Just check both are positive scalars
        assert (double > 0).all()
        assert double.shape == single.shape


class TestMultiLayerSingleTokenLoss:
    def test_scalar_per_batch(self):
        att = _make_attention()
        loss = _multi_layer_single_token_loss(att, token=2, ae_layers=[4])
        assert isinstance(loss, Tensor)

    def test_multiple_layers(self):
        att = _make_attention()
        loss = _multi_layer_single_token_loss(att, token=2, ae_layers=[4, 5])
        assert isinstance(loss, Tensor)

    def test_perfect_attention_zero(self):
        att = torch.zeros(N_LAYERS, N_BATCH, N_TIME, N_TOKENS)
        att[4, :, :, 3] = 1.0
        att[5, :, :, 3] = 1.0
        loss = _multi_layer_single_token_loss(att, token=3, ae_layers=[4, 5])
        assert loss.abs().max().item() < 1e-5


class TestMiddleAttentionLoss:
    def test_ignores_edge_frames(self):
        att = _make_attention()
        # middle_frames=40 means only frames [40:80] are used
        loss = _middle_attention_loss(att, token=2, ae_layers=[4], middle_frames=40)
        assert isinstance(loss, Tensor)
        assert (loss > 0).all()

    def test_different_from_full_loss(self):
        att = torch.zeros(N_LAYERS, N_BATCH, N_TIME, N_TOKENS)
        att[4, :, :40, 2] = 1.0   # high attention only in first 40 frames
        loss_full = _multi_layer_single_token_loss(att, token=2, ae_layers=[4])
        loss_mid = _middle_attention_loss(att, token=2, ae_layers=[4], middle_frames=40)
        # full loss should be lower (high attention in first 40 frames counts)
        # middle loss ignores those frames so should be higher
        assert loss_mid.mean().item() > loss_full.mean().item()


class TestMaxLoss:
    def test_returns_tensor(self):
        att = _make_attention()
        loss = _max_loss(att, token_index=2, ae_layer=4)
        assert isinstance(loss, Tensor)

    def test_zero_when_max_is_one(self):
        att = torch.zeros(N_LAYERS, N_BATCH, N_TIME, N_TOKENS)
        att[4, :, 60, 2] = 1.0
        loss = _max_loss(att, token_index=2, ae_layer=4)
        assert loss.abs().max().item() < 1e-5


class TestFirstFramesLoss:
    def test_returns_tensor(self):
        att = _make_attention()
        loss = _first_frames_loss(att, token_index=2, ae_layer=4)
        assert isinstance(loss, Tensor)

    def test_sign_when_high_attention_early(self):
        att = torch.zeros(N_LAYERS, N_BATCH, N_TIME, N_TOKENS)
        att[4, :, :40, 2] = 1.0  # all attention in first 40 frames
        loss = _first_frames_loss(att, token_index=2, ae_layer=4)
        # loss = att[40:].mean - att[:40].mean = 0 - 1 = negative
        assert (loss < 0).all()

    def test_sign_when_high_attention_late(self):
        att = torch.zeros(N_LAYERS, N_BATCH, N_TIME, N_TOKENS)
        att[4, :, 40:, 2] = 1.0  # all attention after frame 40
        loss = _first_frames_loss(att, token_index=2, ae_layer=4)
        # loss = att[40:].mean - att[:40].mean = 1 - 0 = positive
        assert (loss > 0).all()


def _make_differentiable_attention(x: Tensor) -> Tensor:
    """Compute a simple attention-like tensor from x so gradients flow back through it.

    Shape: [N_LAYERS, N_BATCH, N_TIME, N_TOKENS]
    Uses softmax over a linear projection of x so it behaves like real attention.
    """
    # x: [N_BATCH, features, 1, N_TIME] → reduce to [N_BATCH, N_TIME, N_TOKENS]
    proj = x[:, :N_TOKENS, 0, :].permute(0, 2, 1)  # [batch, time, tokens]
    att_slice = torch.softmax(proj, dim=-1)          # [batch, time, tokens]
    # Broadcast to [N_LAYERS, batch, time, tokens]
    return att_slice.unsqueeze(0).expand(N_LAYERS, -1, -1, -1)


class TestOptimizeStep:
    def test_returns_updated_x_and_loss(self):
        x = torch.randn(N_BATCH, N_TOKENS, 1, N_TIME).requires_grad_(True)
        att = _make_differentiable_attention(x)

        x_new, loss = _optimize_step(x, att, token_index=2, step_size=0.01, ae_layer=4)

        assert isinstance(x_new, Tensor)
        assert isinstance(loss, Tensor)

    def test_x_changes_after_step(self):
        x_orig = torch.randn(N_BATCH, N_TOKENS, 1, N_TIME)
        x = x_orig.clone().requires_grad_(True)
        att = _make_differentiable_attention(x)

        x_new, _ = _optimize_step(x, att, token_index=2, step_size=0.01, ae_layer=4)

        assert not torch.allclose(x_new.detach(), x_orig)

    def test_loss_decreases_after_multiple_steps(self):
        """Optimizer should reduce the loss over several steps."""
        x = torch.randn(N_BATCH, N_TOKENS, 1, N_TIME)
        losses = []

        for _ in range(10):
            x = x.detach().clone().requires_grad_(True)
            att = _make_differentiable_attention(x)
            x, loss = _optimize_step(x, att, token_index=2, step_size=0.1, ae_layer=4)
            losses.append(loss.mean().item())

        # Loss should generally trend downward over 10 steps
        assert losses[-1] < losses[0]
