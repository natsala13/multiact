from contextlib import nullcontext

import json
import click
from einops import rearrange, repeat
import numpy as np
from pathlib import Path
import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity
import wandb

from utils.fixseed import fixseed
from data_loaders.get_data import get_dataset_loader
from model.cfg_sampler import ClassifierFreeSampleModel
import data_loaders.humanml.utils.paramUtil as paramUtil
from data_loaders.normalizers import HumanMlNormalizer
from data_loaders.humanml.utils.plot_script import plot_3d_motion, plot_batch_motions
from diffusion.respace import SpacedDiffusion
from sample.generate import create_condition, generate_motion, denormalize_motion
from utils.model_util import create_model, load_saved_model, create_gaussian_diffusion
from model.mdm_base import MdmBase
from tests.benchmarks import find_benchmark


FPS = 20
N_FRAMES = 120
DATASET = 'humanml'
SAVE_DIR = Path('out/debug/')
if not SAVE_DIR.exists():
    SAVE_DIR.mkdir(parents=True)
GUIDANCE_PARAM = 2.5
SKELETON = paramUtil.t2m_kinematic_chain
# MODEL_PATH = Path('models/best_sigal/best.pt')
# MODEL_PATH = Path('models/pious/last.pt')
EXAMPLE_PROMPT = 'person is jumping while boxing.'
SEED = 1304
SET_PROMPS = [
    'person is jumping while boxing',
    'person is walking in half a circle with hands up',
    'person is walking in reverse with hands up',  # he walks circle - why?
    'person is walking backwards with hands up',
    'person is squating deep down before jumping very high',
    'person is squatting with his hands up',
    'person is walking in half a circle while scratching his head',
    'person is dancing salsa while stumbling and falling down',
]



def _load_model_args(model_path):
    json_args = model_path.parent / 'args.json'
    with open(json_args, 'r', encoding='utf-8') as f:
        res = json.load(f)

    res['num_layers'] = res.pop('layers')
    if 'data_rep' in res:
        del res['data_rep']
    return res


def _load_model(model_args: dict, model_path: Path, guidance_param: float) -> MdmBase:
    my_model = create_model(
        **model_args
    )

    print(f"Loading checkpoints from [{model_path}]...")
    load_saved_model(my_model, model_path, use_avg=model_args['use_ema'])

    if guidance_param != 1:
        my_model = ClassifierFreeSampleModel(my_model, model_args['diffusion_steps'])
    my_model.cuda()
    my_model.eval()  # disable random masking

    return my_model


def _create_model_and_diffusion(model_path: Path, guidance_param: float) -> tuple[MdmBase, SpacedDiffusion, HumanMlNormalizer]:
    model_args = _load_model_args(model_path)
    model = _load_model(model_args, model_path, guidance_param)
    diffusion = create_gaussian_diffusion(model_args['diffusion_steps'])
    normalizer = HumanMlNormalizer().cuda()

    return model, diffusion, normalizer


def _create_toy_prompt(action: str, action2: str | None = None):
    return f'a person {action}' + ('' if action2 is None else f' and then {action2}')


def simple_motion_generation(
        model : MdmBase,
        diffusion,
        normalizer,
        guidance_param : float,
        seeds : list[int],
        prompt : str,
        same_image : bool = False,
        name: str = '',
        plot: bool = True,
        save_dir: Path = SAVE_DIR,
        save_npy: bool = False,
        hide_title: bool = False,
        **kwargs
    ):
    """Genrate a motion given a model and a prompt - save output as mp4."""
    batch_size = len(prompt) if isinstance(prompt, list) else 1
    cond = create_condition(
        prompt,
        None,
        scale=guidance_param,
    )

    prompt = prompt if isinstance(prompt, list) else [prompt]
    for seed in seeds:
        fixseed(seed)

        init_image, noise = None, None
        if same_image:
            init_image_1 = torch.randn(1, model.njoints, model.nfeats, N_FRAMES).cuda()
            init_image = repeat(init_image_1, '1 j f t -> b j f t', b=batch_size)

            noise_1 = torch.randn(1, model.njoints, model.nfeats, N_FRAMES).cuda()
            noise = repeat(noise_1, '1 j f t -> b j f t', b=batch_size)

        sample = generate_motion(model, diffusion, cond, n_frames=N_FRAMES, batch_size=batch_size, init_image=init_image, noise=noise, **kwargs)  # 1, 263, 1, 120
        norm_sample, _, _ = denormalize_motion(sample, normalizer, 1, N_FRAMES, model.data_rep)  # 1, 22, 3, 120
        motion = rearrange(norm_sample.detach().cpu().numpy(), 'batch joints features time -> batch time joints features')

        save_file = None
        if plot:
            save_dir.mkdir(parents=True, exist_ok=True)
            save_file = save_dir / f'{name}.mp4'
            # if batch_size > 1:
            plot_batch_motions(save_file, SKELETON, motion, dataset=DATASET, titles=prompt, fps=FPS, hide_title=hide_title)
            # else:
            #     plot_3d_motion(save_file, SKELETON, motion[0], dataset=DATASET, title=prompt[0], fps=FPS)

        if save_npy:
            # temp = normalizer.backward(rearrange(sample, 'batch features 1 time -> batch 1 time features')).float()
            # np.save(save_dir / f'{name}.npy', rearange(temp.detach().cpu().numpy(), 'batch 1 time features -> batch time features'))
            np.save(save_dir / f'{name}.npy', sample.detach().cpu().numpy())
        return sample, save_file


def nested_motion_generation(
        model : MdmBase,
        diffusion,
        normalizer,
        guidance_param : float,
        seed : int,
        action: str,
        action2: str | None = None
    ):
    """Generate nested motion genereation."""
    fixseed(seed)

    prompt = _create_toy_prompt(action, action2)

    cond = create_condition(
        prompt,
        None,
        scale=guidance_param,
    )
    sample = generate_motion(model, diffusion, cond, n_frames=N_FRAMES, batch_size=1)  # 1, 263, 1, 120

    norm_sample, _, _ = denormalize_motion(sample, normalizer, 1, N_FRAMES, model.data_rep)  # 1, 22, 3, 120
    motion = rearrange(norm_sample.cpu().numpy()[0], 'joints features time -> time joints features')

    save_file = SAVE_DIR / f'{action}_{action2 if action2 else ""}_g{guidance_param}_{seed}.mp4'
    # 120, 22, 3
    plot_3d_motion(save_file, SKELETON, motion, dataset=DATASET, title=prompt, fps=FPS)


def _similarity_to_prompt(text_embeddings: Tensor, motion_embeddings: Tensor) -> tuple[list[float], float]:
    distance = ((text_embeddings - motion_embeddings)**2).sum(dim=1).tolist()
    return distance, sum(distance) / len(distance)


def norm_cosine_distance(x1, x2):
    x1_n = torch.nn.functional.normalize(x1, dim=-1)
    x2_n = torch.nn.functional.normalize(x2, dim=-1)
    sim_matrix = torch.matmul(x1_n, x2_n.T).squeeze()
    return (1-sim_matrix) / 2 


# @torch.no_grad()
# def cosine_similarity(a: Tensor, b: Tensor) -> Tensor:
#     return mse_loss(a, b, reduction='none').mean(-1)


@click.group()
def cli():
    """Command-line interface for motion generation and analysis."""


@cli.command('generate')
@click.option('--model', required=True, type=Path, help='Path to the model')
@click.option('--prompt', required=True, type=str, help='Prompt')
@click.option('--guidance_param', '-g', type=float, default=2.5, help='Guidance parameter')
@click.option('--seed', type=int, default=SEED, help='Seed for random number generator')
@click.option('--ae', type=str, default='', help='Attend and excite token to apply optimization to.')
@click.option('--plot_signal', type=str, default='', help='Plot signal')
@click.option('--save_npy', is_flag=True, help='Save npy file')
@click.option('--save_dir', type=Path, default=SAVE_DIR, help='Save directory')
def simple_generate_command(model, guidance_param, seed, prompt, ae, plot_signal, save_npy, save_dir):
    """Generate simple motion based on the provided model and save as mp4 and npy file."""
    model, diffusion, normalizer = _create_model_and_diffusion(model, guidance_param)

    simple_motion_generation(
        model,
        diffusion,
        normalizer,
        guidance_param,
        [seed],
        [prompt],
        attend_excite_token=ae,
        plot_signal=plot_signal,
        same_image=True,
        save_npy=save_npy,
        save_dir=save_dir,
        name=f'{prompt.replace(" ", "_")}_{seed}',
    )

@cli.command('generate3')
@click.option('--model', required=True, type=Path, help='Path to the model')
@click.option('--seed', type=int, default=1304, help='Seeds for random number generator')
@click.option('--prompt', type=str, default='person is jumping very high one time', help='Prompt')
@click.option('--ae', type=str, default='', help='Attend and excite token to apply optimization to.')
@click.option('--batch', '-b', type=int, default=3, help='Batch size')
@click.option('--plot_signal', '-p', type=str, default='', help='Plot signal')
@click.option('--save_dir', type=Path, default=SAVE_DIR, help='Save directory')
@click.option('--ae_layer', '-l', type=int, default=4, help='AE layer')
@click.option('--ae_steps', '-n', type=int, default=12, help='Number of steps')
@click.option('--step_size', '-s', type=float, default=0.01, help='Step size')
@click.option('--apply_ae_steps', '-a', type=int, default=46, help='Apply AE steps')
def generate_batch_motion_command(model: Path, seed: int, prompt: str, batch: int, ae: str, plot_signal: str, save_dir: Path, ae_layer: int, ae_steps: int, step_size: float, apply_ae_steps: int):
    """Generate simple motion based on the provided model."""
    # assert plot_signal == '' or batch == 1, 'Batch size must be 1 when plotting signal'

    model, diffusion, normalizer = _create_model_and_diffusion(model, GUIDANCE_PARAM)

    contex_grad = torch.no_grad() if ae == '' else nullcontext()
    prompts = [prompt] * batch
    name = f'{f"ae_{ae}_" if ae else ""}{prompt.replace(" ", '_')}'

    with contex_grad:
        simple_motion_generation(
            model,
            diffusion,
            normalizer,
            GUIDANCE_PARAM,
            [seed],
            prompts,
            attend_excite_token=ae,
            same_image=False,
            plot_signal=plot_signal,
            name=name,
            save_dir=save_dir,
            ae_layer=ae_layer,
            ae_steps=ae_steps,
            ae_step_size=step_size,
            apply_ae_steps=apply_ae_steps,
        )




def _eval_motion_generation_r_precision(
    model: Path,
    seed: int,
    prompt: str,
    batch: int = 3,
    ae: str = '',
    plot_signal: str = '',
    ae_layer: int = -1,
    ae_steps: int = -1,
    step_size: float = -1,
    apply_ae_steps: int = -1,
    ae_loss_method: str = 'single',
    second_token: str = '',
    save_dir: Path = SAVE_DIR,
    save_npy: bool = False,
    middle_frames: int = 0,
    offline: bool = True,
    hide_title: bool = False,
):
    """Generate simple motion based on the provided model."""

    if not offline:
        wandb.init(entity='ca_signal', project='ae_benchmark')
        wandb.config.update({
            'prompt': prompt,
            'ae': ae,
            'ae_layer': ae_layer,
            'ae_steps': ae_steps,
            'step_size': step_size,
            'apply_ae_steps': apply_ae_steps,
            'ae_loss_method': ae_loss_method,
            'second_token': second_token,
            'middle_frames': middle_frames,
        })

    click.echo(f'Evaluating AE - {ae} for prompt - {prompt} l {ae_layer} s {step_size} step size {ae_steps} apply {apply_ae_steps}')
    model, diffusion, normalizer = _create_model_and_diffusion(model, GUIDANCE_PARAM)

    prompts = [prompt] * batch
    contex_grad = torch.no_grad() if ae == '' else nullcontext()

    if ae != '':
        name = f'ae_{ae}_l{ae_layer}_n{ae_steps}_s{step_size}_a{apply_ae_steps}_m{ae_loss_method}_t{second_token}_s{seed}_b{batch}'
    else:
        name = f'baseline_{prompt.replace(' ', '_')}_{seed}'

    save_dir = save_dir / prompt.replace(' ', '_')
    with contex_grad:
        sample, save_file = simple_motion_generation(
            model,
            diffusion,
            normalizer,
            GUIDANCE_PARAM,
            [seed],
            prompts,
            attend_excite_token=ae,
            name=name,
            same_image=False,
            plot=batch <= 3,
            plot_signal=plot_signal,
            ae_layer=ae_layer,
            ae_steps=ae_steps,
            ae_step_size=step_size,
            apply_ae_steps=apply_ae_steps,
            ae_loss_method=ae_loss_method,
            second_token=second_token,
            middle_frames=middle_frames,
            save_dir=save_dir,
            save_npy=save_npy,
            hide_title=hide_title or batch > 3,
        )

    if not offline:
        wandb.finish()

    return save_file, {}

def _ae_token_index_from_prompt(prompt: str, index: int) -> str | None:
    boring_tokens = ['his', 'a', 'the', 'and', 'is', 'in', 'their', 'from', 'with']
    filter_tokens = [token for token in prompt.split(' ') if token not in boring_tokens]
    return filter_tokens[index] if index < len(filter_tokens) else None


def _ae_token_index_from_benchmark(benchmark: dict, prompt: str, index: int) -> str:
    if index >= len(benchmark[prompt]):
        raise ValueError(f'ae_i {index} is out of range for prompt {prompt}')
    return benchmark[prompt][index]


@cli.command('eval')
@click.option('--model', required=True, type=Path, help='Path to the model')
@click.option('--seed', type=int, default=1304, help='Seeds for random number generator')
@click.option('--prompt', type=str, default='', help='Prompt')
@click.option('--prompt_index', '-i', type=int, default=-1, help='Index of the prompt to evaluate from the benchmark')
@click.option('--ae', type=str, default='', help='Attend and excite token to apply optimization to.')
@click.option('--ae_i', type=int, default=-1, help='0 stands for prefix AE, 1 is suffix.')
@click.option('--batch', '-b', type=int, default=3, help='Batch size')
@click.option('--plot_signal', '-p', type=str, default='', help='Plot signal')
@click.option('--ae_layer', '-l', type=int, default=4, help='AE layer')
@click.option('--ae_steps', '-n', type=int, default=12, help='Number of steps')
@click.option('--step_size', '-s', type=float, default=0.005, help='Step size')
@click.option('--apply_ae_steps', '-a', type=int, default=47, help='Apply AE steps')
@click.option('--ae_loss_method', '-m', type=str, default='single', help='AE loss method')
@click.option('--second_token', '-t', type=str, default='', help='Second token')
@click.option('--second_token_i', type=int, default=-1, help='Second token index to take from benchmark')
@click.option('--middle_frames', '-mf', type=int, default=0, help='Optimize attention on middle frames only - att[mf:120-mf]')
@click.option('--save_dir', type=Path, default=SAVE_DIR, help='Save directory')
@click.option('--save_npy', is_flag=True, help='Save npy file')
@click.option('--offline', '-o', is_flag=True, help='Run offline')
@click.option('--benchmark_name', type=str, default='', help='Benchmark name')
@click.option('--hide_title', '-ht', is_flag=True, help='Hide title')
def eval_motion_generation_r_precision(
    model: Path,
    seed: int,
    prompt: str,
    prompt_index: int,
    batch: int,
    ae: str,
    ae_i: int,
    plot_signal: str,
    ae_layer: int,
    ae_steps: int,
    step_size: float,
    apply_ae_steps: int,
    ae_loss_method: str,
    second_token: str,
    second_token_i: int,
    middle_frames: int,
    save_dir: Path,
    save_npy: bool,
    offline: bool,
    benchmark_name: str,
    hide_title: bool,
):
    assert prompt == '' or prompt_index == -1, 'Prompt and prompt_index cannot be provided together'
    assert ae == '' or ae_i == -1, 'AE and ae_i cannot be provided together'
    assert ae_i == -1 or prompt_index != -1, 'ae_i must be provided with prompt_index'
    assert second_token_i == -1 or second_token == '', f'Second token {second_token} cannot be provided with second_token_i {second_token_i}'
    assert benchmark_name != '' or prompt != '' , 'Benchmark or prompt must be provided'
    benchmark = find_benchmark(benchmark_name)

    if prompt == '':
        assert benchmark is not None, f'Benchmark {benchmark_name} not found'
        prompt = list(benchmark.keys())[prompt_index]
        if ae_i != -1:
            if benchmark[prompt] == 'all':
                ae = _ae_token_index_from_prompt(prompt, ae_i)
                if ae is None:
                    wandb.run.summary["status"] = "killed_early"
                    wandb.run.finish()
                    return
            else:
                ae = _ae_token_index_from_benchmark(benchmark, prompt, ae_i)
        if second_token_i != -1:
            second_token = benchmark[prompt][second_token_i]

    save_files, _ = _eval_motion_generation_r_precision(
        model,
        seed,
        prompt=prompt,
        batch=batch,
        ae=ae,
        plot_signal=plot_signal,
        ae_layer=ae_layer,
        ae_steps=ae_steps,
        step_size=step_size,
        apply_ae_steps=apply_ae_steps,
        ae_loss_method=ae_loss_method,
        second_token=second_token,
        middle_frames=middle_frames,
        save_dir=save_dir,
        save_npy=save_npy,
        offline=offline,
        hide_title=hide_title,
    )


COMMANDS = [
    {'prompt': 'a person sits down while drinking from a cup'},
    {'prompt': 'a person walks from side to side while jumping very high'},
    {'prompt': 'a person sits down while drinking from a cup', 'ae': 'sits', 'ae_layer': 5, 'ae_steps': 9, 'step_size': 0.02, 'apply_ae_steps': 46},
    {'prompt': 'a person walks from side to side while jumping very high', 'ae': 'walks', 'ae_layer': 4, 'ae_steps': 12, 'step_size': 0.015, 'apply_ae_steps': 47},
    {'prompt': 'a person runs while waving their arms'},
    {'prompt': 'a person sits down while drinking from a cup'},
    {'prompt': 'a person turns around while pointing forward'},
    {'prompt': 'a person walks from side to side while jumping very high'},
    {'prompt': 'a person is jumping while boxing'},
    {'prompt': 'a person walks backwards while raising his hands up'},
    {'prompt': 'a person dancing salsa while stumbling and falling down'},
    {'prompt': 'a person squat while scratching his head'},
    {'prompt': 'a person squat while clapping his hands'},
    {'prompt': 'a person walks in half a circle while waving hello'},
    {'prompt': 'a person runs while waving their arms', 'ae': 'waving', 'ae_layer': 4, 'ae_steps': 9, 'step_size': 0.02, 'apply_ae_steps': 46},
    {'prompt': 'a person sits down while drinking from a cup', 'ae': 'drinking', 'ae_layer': 3, 'ae_steps': 6, 'step_size': 0.02, 'apply_ae_steps': 46},
    {'prompt': 'a person turns around while pointing forward', 'ae': 'pointing', 'ae_layer': 4, 'ae_steps': 6, 'step_size': 0.01, 'apply_ae_steps': 46},
    {'prompt': 'a person walks from side to side while jumping very high', 'ae': 'jumping', 'ae_layer': 4, 'ae_steps': 12, 'step_size': 0.02, 'apply_ae_steps': 47},
    {'prompt': 'a person is jumping while boxing', 'ae': 'boxing', 'ae_layer': 5, 'ae_steps': 6, 'step_size': 0.01, 'apply_ae_steps': 46},
    {'prompt': 'a person walks backwards while raising his hands up', 'ae': 'raising', 'ae_layer': 5, 'ae_steps': 12, 'step_size': 0.01, 'apply_ae_steps': 47},
    {'prompt': 'a person dancing salsa while stumbling and falling down', 'ae': 'stumbling', 'ae_layer': 3, 'ae_steps': 6, 'step_size': 0.01, 'apply_ae_steps': 46},
    {'prompt': 'a person squat while scratching his head', 'ae': 'scratching', 'ae_layer': 4, 'ae_steps': 9, 'step_size': 0.01, 'apply_ae_steps': 46},
    {'prompt': 'a person squat while clapping his hands', 'ae': 'clapping', 'ae_layer': 3, 'ae_steps': 12, 'step_size': 0.02, 'apply_ae_steps': 46},
    {'prompt': 'a person walks in half a circle while waving hello', 'ae': 'waving', 'ae_layer': 4, 'ae_steps': 12, 'step_size': 0.015, 'apply_ae_steps': 46},
]



@cli.command('command')
@click.option('--model', required=True, type=Path, help='Path to the model')
@click.option('--seed', type=int, default=1304, help='Seeds for random number generator')
@click.option('--index', '-i', type=int, default=-1, help='Index of the command to run')
@click.option('--batch', '-b', type=int, default=3, help='Batch size')
@click.option('--save_dir', type=Path, default=SAVE_DIR, help='Save directory')
def run_command(
    model: Path,
    seed: int,
    index: int,
    batch: int,
    save_dir: Path,
):
    command = COMMANDS[index]

    _eval_motion_generation_r_precision(
        model,
        seed,
        batch=batch,
        save_dir=save_dir,
        **command,
    )


if __name__ == '__main__':
    cli()
