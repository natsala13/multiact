"""Unit tests for cfg_sampler.py (ClassifierFreeSampleModel)."""
import pytest
import torch
import torch.nn as nn
from unittest.mock import MagicMock, patch

from model.cfg_sampler import ClassifierFreeSampleModel


class _DummyModel(nn.Module):
    """Minimal model stub that returns predictable tensors."""

    def __init__(self, output_val_cond=1.0, output_val_uncond=0.0):
        super().__init__()
        self.cond_mask_prob = 0.1
        self.njoints = 263
        self.nfeats = 1
        self.data_rep = 'hml_vec'
        self._cond_val = output_val_cond
        self._uncond_val = output_val_uncond
        # Dummy parameter so ClassifierFreeSampleModel can call .parameters()
        self._p = nn.Parameter(torch.zeros(1))

    def forward(self, x, timesteps, uncond=False, **kwargs):
        val = self._uncond_val if uncond else self._cond_val
        return torch.full_like(x, val)


class TestClassifierFreeSampleModel:
    def _make_cfg(self, cond=1.0, uncond=0.0, steps=50):
        inner = _DummyModel(output_val_cond=cond, output_val_uncond=uncond)
        return ClassifierFreeSampleModel(inner, steps=steps)

    def test_init_requires_cond_mask_prob(self):
        inner = _DummyModel()
        inner.cond_mask_prob = 0.0
        with pytest.raises(AssertionError):
            ClassifierFreeSampleModel(inner, steps=50)

    def test_forward_combines_outputs(self):
        cfg = self._make_cfg(cond=2.0, uncond=0.0)
        x = torch.zeros(1, 263, 1, 120)
        t = torch.tensor([10])
        out = cfg(x, t, scale=2.5)
        # Expected: uncond + scale*(cond - uncond) = 0 + 2.5*(2-0) = 5.0
        assert torch.allclose(out, torch.full_like(out, 5.0))

    def test_scale_one_returns_cond(self):
        cfg = self._make_cfg(cond=3.0, uncond=1.0)
        x = torch.zeros(1, 263, 1, 120)
        t = torch.tensor([5])
        out = cfg(x, t, scale=1.0)
        # scale=1 → uncond + 1*(cond - uncond) = cond = 3.0
        assert torch.allclose(out, torch.full_like(out, 3.0))

    def test_scale_zero_returns_uncond(self):
        cfg = self._make_cfg(cond=3.0, uncond=1.0)
        x = torch.zeros(1, 263, 1, 120)
        t = torch.tensor([5])
        out = cfg(x, t, scale=0.0)
        # scale=0 → uncond
        assert torch.allclose(out, torch.full_like(out, 1.0))

    def test_distances_recorded_per_timestep(self):
        cfg = self._make_cfg(cond=2.0, uncond=0.0)
        x = torch.zeros(1, 263, 1, 10)
        for t_val in [10, 5, 1]:
            t = torch.tensor([t_val])
            cfg(x, t, scale=2.5)
        assert set(cfg.all_dists.keys()) == {10, 5, 1}

    def test_attribute_delegation(self):
        cfg = self._make_cfg()
        # Attributes on the inner model are accessible via __getattr__
        assert cfg.njoints == 263
        assert cfg.nfeats == 1
        assert cfg.data_rep == 'hml_vec'

    def test_output_shape_preserved(self):
        cfg = self._make_cfg()
        for shape in [(1, 263, 1, 60), (2, 263, 1, 120), (4, 263, 1, 30)]:
            x = torch.zeros(*shape)
            t = torch.tensor([1] * shape[0])
            out = cfg(x, t, scale=2.5)
            assert out.shape == x.shape
