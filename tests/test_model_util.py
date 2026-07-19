"""Tests for utils/model_util.py — model creation and loading."""
import json
from pathlib import Path

import pytest
import torch

MODEL_PATH = Path('models/ofir_decoder/model000430000.pt')


def _load_args() -> dict:
    json_args = MODEL_PATH.parent / 'args.json'
    with open(json_args, 'r', encoding='utf-8') as f:
        res = json.load(f)
    res['num_layers'] = res.pop('layers')
    if 'data_rep' in res:
        del res['data_rep']
    return res


@pytest.mark.integration
class TestCreateModel:
    def test_creates_model(self):
        from utils.model_util import create_model
        args = _load_args()
        model = create_model(**args)
        assert model is not None

    def test_model_has_expected_attributes(self):
        from utils.model_util import create_model
        args = _load_args()
        model = create_model(**args)
        assert hasattr(model, 'njoints')
        assert hasattr(model, 'nfeats')
        assert hasattr(model, 'data_rep')

    def test_njoints_is_263_for_humanml(self):
        from utils.model_util import create_model
        args = _load_args()
        model = create_model(**args)
        assert model.njoints == 263

    def test_model_loads_checkpoint(self):
        from utils.model_util import create_model, load_saved_model
        args = _load_args()
        model = create_model(**args)
        loaded = load_saved_model(model, MODEL_PATH, use_avg=args['use_ema'])
        assert loaded is model  # returns same object

    def test_model_cuda(self):
        if not torch.cuda.is_available():
            pytest.skip('CUDA not available')
        from utils.model_util import create_model, load_saved_model
        args = _load_args()
        model = create_model(**args)
        load_saved_model(model, MODEL_PATH, use_avg=args['use_ema'])
        model.cuda()
        param = next(model.parameters())
        assert param.is_cuda


@pytest.mark.integration
class TestCreateGaussianDiffusion:
    def test_creates_diffusion(self):
        from utils.model_util import create_gaussian_diffusion
        diff = create_gaussian_diffusion(diffusion_steps=50)
        assert diff is not None

    def test_diffusion_steps_stored(self):
        from utils.model_util import create_gaussian_diffusion
        diff = create_gaussian_diffusion(diffusion_steps=100)
        assert diff.num_timesteps == 100

    def test_default_cosine_schedule(self):
        from utils.model_util import create_gaussian_diffusion
        diff = create_gaussian_diffusion(diffusion_steps=50, noise_schedule='cosine')
        assert diff is not None

    def test_linear_schedule(self):
        from utils.model_util import create_gaussian_diffusion
        diff = create_gaussian_diffusion(diffusion_steps=50, noise_schedule='linear')
        assert diff is not None

    def test_betas_in_valid_range(self):
        from utils.model_util import create_gaussian_diffusion
        diff = create_gaussian_diffusion(diffusion_steps=50)
        assert (diff.betas > 0).all()
        assert (diff.betas < 1).all()
