"""Shared fixtures for all tests."""
import json
from pathlib import Path

import pytest
import torch

MODEL_PATH = Path('models/ofir_decoder/model000430000.pt')
SEED = 1304
N_FRAMES = 120
GUIDANCE_PARAM = 2.5


def _load_model_args(model_path: Path) -> dict:
    json_args = model_path.parent / 'args.json'
    with open(json_args, 'r', encoding='utf-8') as f:
        res = json.load(f)
    res['num_layers'] = res.pop('layers')
    if 'data_rep' in res:
        del res['data_rep']
    return res


def pytest_addoption(parser):
    parser.addoption(
        '--update-golden',
        action='store_true',
        default=False,
        help='Regenerate golden reference .npy files instead of comparing against them.',
    )


@pytest.fixture(scope='session')
def update_golden(request):
    return request.config.getoption('--update-golden')


@pytest.fixture(scope='session')
def model_args():
    return _load_model_args(MODEL_PATH)


@pytest.fixture(scope='session')
def model(model_args):
    from model.cfg_sampler import ClassifierFreeSampleModel
    from utils.model_util import create_model, load_saved_model

    m = create_model(**model_args)
    load_saved_model(m, MODEL_PATH, use_avg=model_args['use_ema'])
    m = ClassifierFreeSampleModel(m, model_args['diffusion_steps'])
    m.cuda()
    m.eval()
    return m


@pytest.fixture(scope='session')
def diffusion(model_args):
    from utils.model_util import create_gaussian_diffusion
    return create_gaussian_diffusion(model_args['diffusion_steps'])


@pytest.fixture(scope='session')
def normalizer():
    from data_loaders.normalizers import HumanMlNormalizer
    return HumanMlNormalizer().cuda()
