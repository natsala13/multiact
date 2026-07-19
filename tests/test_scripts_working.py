"""
Tests that All scripts functionalities are running without crashing.
"""
import subprocess

import pytest

PYTHON = 'python'
GENERATE_SCRIPT = 'sample/generate.py'
TRAIN_SCRIPT = 'train/train_mdm.py'
EXAMPLE_PROMPT = "two people are boxing"
SOLO_CHECKPOINT = "models/haim_decoder/last.pt"


def test_generate_help():
    """Basically tests code compiles."""
    subprocess.check_output([PYTHON, GENERATE_SCRIPT, '--help'])


def test_generate_run():
    """Simple generation run."""
    subprocess.check_output([PYTHON,
                             GENERATE_SCRIPT,
                             "--model_path",
                             SOLO_CHECKPOINT,
                             "--text_prompt",
                             EXAMPLE_PROMPT])


@pytest.mark.parametrize(('arch', 'dataset'), [('trans_dec', 'humanml')])
def test_classic_training_run(arch, dataset):
    """Basic single person training configusrations."""
    command = [PYTHON,
                TRAIN_SCRIPT,
                '--arch', arch,
                '--latent_dim', '512',
                '--dataset', dataset,
                '--batch_size', '1',
                '--ff_size', '1024',
                '--num_frames', '3',
                '--diffusion_steps', '30',
                '--overwrite',
                '--num_steps', '0'
    ]

    print(' '.join(command))

    subprocess.check_output(command)



@pytest.mark.skip("Advanced configurations I don't want to test for now...")
@pytest.mark.parametrize(('arch', 'dataset'), [('trans_dec', 'humanml')])
@pytest.mark.parametrize('second_attention', [True, False])
@pytest.mark.parametrize('norm_twice', [True, False])
def test_training_run(arch, dataset, second_attention, norm_twice):
    """Advanced training configurations flags."""
    command = [PYTHON,
                TRAIN_SCRIPT,
                '--arch', arch,
                '--latent_dim', '512',
                '--dataset', dataset,
                '--batch_size', '1',
                '--ff_size', '1024',
                '--num_frames', '3',
                '--diffusion_steps', '30',
                '--overwrite',
                '--num_steps', '0'
    ]

    if second_attention != '':
        command.append('--second_attention')
    if norm_twice != '':
        command.append('--norm_twice')

    subprocess.check_output(command)
