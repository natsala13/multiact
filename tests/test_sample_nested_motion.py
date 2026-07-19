import json
from pathlib import Path
from einops import rearrange

import pytest

from model.cfg_sampler import ClassifierFreeSampleModel
import data_loaders.humanml.utils.paramUtil as paramUtil
from data_loaders.normalizers import HumanMlNormalizer
from data_loaders.humanml.utils.plot_script import plot_3d_motion
from sample.generate import create_condition, generate_motion, denormalize_motion
from utils.model_util import create_model, load_saved_model, create_gaussian_diffusion


FPS = 20
N_FRAMES = 160
DATASET = 'humanml'
GUIDANCE_PARAM = 2.5
SKELETON = paramUtil.t2m_kinematic_chain
MODEL_PATH = Path('models/best_sigal/best.pt')
EXAMPLE_PROMPT = 'a man walks in half a circle'


@pytest.fixture
def guidance_param():
    return GUIDANCE_PARAM

@pytest.fixture
def model_args():
    # load json file near MODEL.
    json_args = MODEL_PATH.parent / 'args.json'
    with open(json_args) as f:
        res = json.load(f)

    res['num_layers'] = res.pop('layers')
    del res['data_rep']
    return res


@pytest.fixture
def model(model_args, guidance_param):
    _model = create_model(
        **model_args
    )

    print(f"Loading checkpoints from [{MODEL_PATH}]...")
    load_saved_model(_model, MODEL_PATH, use_avg=model_args['use_ema'])

    if guidance_param != 1:
        model = ClassifierFreeSampleModel(_model, model_args['diffusion_steps'])   # wrapping model with the classifier-free sampler
    model.cuda()
    model.eval()  # disable random masking

    return _model


@pytest.fixture
def diffusion(model_args):
    return create_gaussian_diffusion(model_args['diffusion_steps'])


@pytest.fixture
def normalizer():
    # normalizer = InterGenNormalizer() if 'interhuman' in model.data_rep else HumanMlNormalizer()
    return HumanMlNormalizer()


def test_nested_motion(model, diffusion, normalizer, guidance_param):
    cond = create_condition(
        EXAMPLE_PROMPT,
        None,
        scale=guidance_param,
    )
    sample = generate_motion(model, diffusion, cond, n_frames=N_FRAMES, batch_size=1)
    sample, _, _ = denormalize_motion(sample, normalizer, 1, N_FRAMES, model.data_rep)

    motion = rearrange(sample.cpu().numpy()[0], 'joints features time -> time joints features')
    plot_3d_motion('out/example.mp4', SKELETON, motion, dataset=DATASET, title=EXAMPLE_PROMPT, fps=FPS)


def test_attend_excite_motion(model, diffusion, normalizer, guidance_param):
    cond = create_condition(
        EXAMPLE_PROMPT,
        None,
        scale=guidance_param,
    )
    sample = generate_motion(model, diffusion, cond, n_frames=N_FRAMES, batch_size=1)
    sample, _, _ = denormalize_motion(sample, normalizer, 1, N_FRAMES, model.data_rep)

    motion = rearrange(sample.cpu().numpy()[0], 'joints features time -> time joints features')
    plot_3d_motion('out/example.mp4', SKELETON, motion, dataset=DATASET, title=EXAMPLE_PROMPT, fps=FPS)

