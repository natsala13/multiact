"""
Golden-reference tests for the full generation pipeline.

On first run (or with --update-golden), generates motion and saves .npy files to
tests/golden_references/. On subsequent runs, compares against those saved files.

These tests require a GPU and the trained model checkpoint.
Mark: integration
"""
import pytest
import numpy as np
import torch
from pathlib import Path

from sample.generate import create_condition, generate_motion, denormalize_motion
from utils.fixseed import fixseed

GOLDEN_DIR = Path(__file__).parent / 'golden_references'
SEED = 1304
N_FRAMES = 120
GUIDANCE_PARAM = 2.5

# Tolerance for comparison: small float differences are acceptable
RTOL = 1e-4
ATOL = 1e-4


def _save_golden(name: str, arr: np.ndarray):
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    np.save(GOLDEN_DIR / f'{name}.npy', arr)


def _load_golden(name: str) -> np.ndarray:
    path = GOLDEN_DIR / f'{name}.npy'
    assert path.exists(), (
        f'Golden reference {path} does not exist. '
        f'Run with --update-golden to create it.'
    )
    return np.load(path)


def _generate(model, diffusion, prompt: str, seed: int = SEED) -> np.ndarray:
    """Run generation with a fixed seed and return raw sample as numpy.

    prompt must be wrapped in a list — the model does prompt[0] internally.
    """
    fixseed(seed)
    cond = create_condition([prompt], mask=None, scale=GUIDANCE_PARAM)
    with torch.no_grad():
        sample = generate_motion(model, diffusion, cond, n_frames=N_FRAMES, batch_size=1)
    return sample.detach().cpu().numpy()


def _generate_ae(model, diffusion, prompt: str, ae_token: str, ae_layer: int, seed: int = SEED) -> np.ndarray:
    """Run generation with Attend-and-Excite and return raw sample as numpy."""
    fixseed(seed)
    cond = create_condition([prompt], mask=None, scale=GUIDANCE_PARAM)
    sample = generate_motion(
        model,
        diffusion,
        cond,
        n_frames=N_FRAMES,
        batch_size=1,
        attend_excite_token=ae_token,
        ae_layer=ae_layer,
        ae_steps=12,
        ae_step_size=0.01,
        apply_ae_steps=46,
    )
    return sample.detach().cpu().numpy()


@pytest.mark.integration
class TestBaselineGeneration:
    PROMPT = 'a person walks forward and waves hello'
    GOLDEN_NAME = 'baseline_walks_forward_waves'

    def test_output_shape(self, model, diffusion):
        fixseed(SEED)
        arr = _generate(model, diffusion, self.PROMPT)
        assert arr.shape == (1, 263, 1, N_FRAMES)

    def test_output_not_nan(self, model, diffusion):
        arr = _generate(model, diffusion, self.PROMPT)
        assert not np.isnan(arr).any()

    def test_output_not_constant(self, model, diffusion):
        arr = _generate(model, diffusion, self.PROMPT)
        assert arr.std() > 1e-3

    def test_golden_reference(self, model, diffusion, update_golden):
        arr = _generate(model, diffusion, self.PROMPT)
        if update_golden:
            _save_golden(self.GOLDEN_NAME, arr)
            pytest.skip('Golden reference updated.')
        golden = _load_golden(self.GOLDEN_NAME)
        np.testing.assert_allclose(arr, golden, rtol=RTOL, atol=ATOL)

    def test_deterministic_across_runs(self, model, diffusion):
        arr1 = _generate(model, diffusion, self.PROMPT, seed=SEED)
        arr2 = _generate(model, diffusion, self.PROMPT, seed=SEED)
        np.testing.assert_allclose(arr1, arr2, rtol=1e-6, atol=1e-6)

    def test_different_seeds_give_different_output(self, model, diffusion):
        arr1 = _generate(model, diffusion, self.PROMPT, seed=SEED)
        arr2 = _generate(model, diffusion, self.PROMPT, seed=SEED + 1)
        assert not np.allclose(arr1, arr2)


@pytest.mark.integration
class TestBaselineWalksBackward:
    PROMPT = 'a person walks backward and raising his hands'
    GOLDEN_NAME = 'baseline_walks_backward_raising'

    def test_output_shape(self, model, diffusion):
        arr = _generate(model, diffusion, self.PROMPT)
        assert arr.shape == (1, 263, 1, N_FRAMES)

    def test_golden_reference(self, model, diffusion, update_golden):
        arr = _generate(model, diffusion, self.PROMPT)
        if update_golden:
            _save_golden(self.GOLDEN_NAME, arr)
            pytest.skip('Golden reference updated.')
        golden = _load_golden(self.GOLDEN_NAME)
        np.testing.assert_allclose(arr, golden, rtol=RTOL, atol=ATOL)


@pytest.mark.integration
class TestAEGeneration:
    PROMPT = 'a person walks backward and raising his hands'
    AE_TOKEN = 'raising'
    AE_LAYER = 5
    GOLDEN_NAME = 'ae_raising_layer5_walks_backward'

    def test_output_shape(self, model, diffusion):
        arr = _generate_ae(model, diffusion, self.PROMPT, self.AE_TOKEN, self.AE_LAYER)
        assert arr.shape == (1, 263, 1, N_FRAMES)

    def test_output_not_nan(self, model, diffusion):
        arr = _generate_ae(model, diffusion, self.PROMPT, self.AE_TOKEN, self.AE_LAYER)
        assert not np.isnan(arr).any()

    def test_ae_differs_from_baseline(self, model, diffusion):
        baseline = _generate(model, diffusion, self.PROMPT, seed=SEED)
        ae = _generate_ae(model, diffusion, self.PROMPT, self.AE_TOKEN, self.AE_LAYER, seed=SEED)
        # AE should produce different motion than baseline
        assert not np.allclose(baseline, ae, atol=1e-3)

    def test_golden_reference(self, model, diffusion, update_golden):
        arr = _generate_ae(model, diffusion, self.PROMPT, self.AE_TOKEN, self.AE_LAYER)
        if update_golden:
            _save_golden(self.GOLDEN_NAME, arr)
            pytest.skip('Golden reference updated.')
        golden = _load_golden(self.GOLDEN_NAME)
        np.testing.assert_allclose(arr, golden, rtol=RTOL, atol=ATOL)

    def test_deterministic(self, model, diffusion):
        arr1 = _generate_ae(model, diffusion, self.PROMPT, self.AE_TOKEN, self.AE_LAYER, seed=SEED)
        arr2 = _generate_ae(model, diffusion, self.PROMPT, self.AE_TOKEN, self.AE_LAYER, seed=SEED)
        np.testing.assert_allclose(arr1, arr2, rtol=1e-5, atol=1e-5)


@pytest.mark.integration
class TestDenormalizedGeneration:
    """Tests on the full pipeline including denormalization to joint positions."""
    PROMPT = 'a person walks forward and waves hello'
    GOLDEN_NAME = 'denorm_walks_forward_waves'

    def test_joint_position_shape(self, model, diffusion, normalizer):
        arr = _generate(model, diffusion, self.PROMPT)
        sample = torch.from_numpy(arr).cuda()
        out, n_joints, _ = denormalize_motion(sample, normalizer, 1, N_FRAMES, 'hml_vec')
        assert out.shape == (1, 22, 3, N_FRAMES)

    def test_joint_positions_not_nan(self, model, diffusion, normalizer):
        arr = _generate(model, diffusion, self.PROMPT)
        sample = torch.from_numpy(arr).cuda()
        out, _, _ = denormalize_motion(sample, normalizer, 1, N_FRAMES, 'hml_vec')
        assert not torch.isnan(out).any()

    def test_golden_joint_positions(self, model, diffusion, normalizer, update_golden):
        arr = _generate(model, diffusion, self.PROMPT)
        sample = torch.from_numpy(arr).cuda()
        out, _, _ = denormalize_motion(sample, normalizer, 1, N_FRAMES, 'hml_vec')
        joint_arr = out.detach().cpu().numpy()
        if update_golden:
            _save_golden(self.GOLDEN_NAME, joint_arr)
            pytest.skip('Golden reference updated.')
        golden = _load_golden(self.GOLDEN_NAME)
        np.testing.assert_allclose(joint_arr, golden, rtol=RTOL, atol=ATOL)
