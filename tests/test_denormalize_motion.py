"""Tests for denormalize_motion in utils/plot_utils.py."""
import pytest
import torch
import numpy as np

from utils.plot_utils import denormalize_motion
from data_loaders.normalizers import HumanMlNormalizer


@pytest.fixture(scope='module')
def normalizer():
    return HumanMlNormalizer().cuda()


@pytest.mark.integration
class TestDenormalizeMotion:
    def test_hml_vec_output_shape(self, normalizer):
        # [batch, 263, 1, T]
        sample = torch.randn(1, 263, 1, 120).cuda()
        out, n_joints, xyz = denormalize_motion(sample, normalizer, 1, 120, 'hml_vec')
        assert n_joints == 22
        assert xyz == 3
        # Output: [batch, joints, xyz, T]
        assert out.shape == (1, 22, 3, 120)

    def test_hml_vec_22_joints(self, normalizer):
        sample = torch.randn(1, 263, 1, 60).cuda()
        out, n_joints, _ = denormalize_motion(sample, normalizer, 1, 60, 'hml_vec')
        assert n_joints == 22
        assert out.shape[1] == 22

    def test_batch_size_preserved(self, normalizer):
        sample = torch.randn(3, 263, 1, 120).cuda()
        out, _, _ = denormalize_motion(sample, normalizer, 3, 120, 'hml_vec')
        assert out.shape[0] == 3

    def test_output_is_tensor(self, normalizer):
        sample = torch.randn(1, 263, 1, 120).cuda()
        out, _, _ = denormalize_motion(sample, normalizer, 1, 120, 'hml_vec')
        assert isinstance(out, torch.Tensor)

    def test_output_not_nan(self, normalizer):
        sample = torch.randn(1, 263, 1, 120).cuda()
        out, _, _ = denormalize_motion(sample, normalizer, 1, 120, 'hml_vec')
        assert not torch.isnan(out).any()
