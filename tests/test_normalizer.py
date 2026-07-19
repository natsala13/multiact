"""Unit tests for HumanMlNormalizer (forward/backward, invertibility)."""
import pytest
import torch
import numpy as np
from data_loaders.normalizers import HumanMlNormalizer, Base_Normalizer


class TestBaseNormalizer:
    def _make(self, dim=263, seed=0):
        rng = np.random.default_rng(seed)
        mean = rng.random(dim).astype(np.float32)
        std = rng.random(dim).astype(np.float32) + 0.1  # avoid zero std
        return Base_Normalizer(mean, std)

    def test_forward_backward_invertible(self):
        norm = self._make()
        x = torch.randn(2, 263)
        x_norm = norm.forward(x)
        x_back = norm.backward(x_norm)
        assert torch.allclose(x, x_back, atol=1e-5)

    def test_forward_zero_mean(self):
        norm = self._make()
        # If x equals the mean, forward should give zeros
        mean_t = norm.motion_mean.clone()
        x = mean_t.unsqueeze(0).expand(4, -1)
        x_norm = norm.forward(x)
        assert torch.allclose(x_norm, torch.zeros_like(x_norm), atol=1e-5)

    def test_backward_mean_gives_mean(self):
        norm = self._make()
        # If x_norm is zeros, backward should give the mean
        x_norm = torch.zeros(4, 263)
        x_back = norm.backward(x_norm)
        assert torch.allclose(x_back, norm.motion_mean.unsqueeze(0).expand(4, -1), atol=1e-5)

    def test_forward_std_one(self):
        # Input = mean + std → output should be 1.0
        norm = self._make()
        x = (norm.motion_mean + norm.motion_std).unsqueeze(0)
        x_norm = norm.forward(x)
        assert torch.allclose(x_norm, torch.ones_like(x_norm), atol=1e-5)

    def test_cuda_moves_tensors(self):
        if not torch.cuda.is_available():
            pytest.skip('CUDA not available')
        norm = self._make()
        norm.cuda()
        assert norm.motion_mean.is_cuda
        assert norm.motion_std.is_cuda

    def test_cuda_forward_backward(self):
        if not torch.cuda.is_available():
            pytest.skip('CUDA not available')
        norm = self._make().cuda() if hasattr(self._make(), 'cuda') else self._make()
        norm.cuda()
        x = torch.randn(2, 263).cuda()
        x_back = norm.backward(norm.forward(x))
        assert torch.allclose(x, x_back, atol=1e-5)

    def test_output_dtype_preserved(self):
        norm = self._make()
        x = torch.randn(2, 263, dtype=torch.float32)
        assert norm.forward(x).dtype == torch.float32
        assert norm.backward(x).dtype == torch.float32


class TestHumanMlNormalizer:
    def test_loads_from_disk(self):
        norm = HumanMlNormalizer()
        assert norm.motion_mean.shape == (263,)
        assert norm.motion_std.shape == (263,)

    def test_std_positive(self):
        norm = HumanMlNormalizer()
        assert (norm.motion_std > 0).all()

    def test_invertible_on_realistic_input(self):
        norm = HumanMlNormalizer()
        # Simulate realistic motion: values near the mean
        x = norm.motion_mean.unsqueeze(0).expand(4, -1) + 0.1 * torch.randn(4, 263)
        x_back = norm.backward(norm.forward(x))
        assert torch.allclose(x, x_back, atol=1e-5)

    def test_cuda_roundtrip(self):
        if not torch.cuda.is_available():
            pytest.skip('CUDA not available')
        norm = HumanMlNormalizer().cuda()
        x = torch.randn(2, 263).cuda()
        assert torch.allclose(x, norm.backward(norm.forward(x)), atol=1e-5)
