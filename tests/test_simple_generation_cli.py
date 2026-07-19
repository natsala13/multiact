"""CLI integration tests for tests/simple_generation.py."""
import subprocess
import sys
from pathlib import Path

import pytest

PYTHON = sys.executable
SCRIPT = 'tests/simple_generation.py'
MODEL = 'models/ofir_decoder/model000430000.pt'
PROMPT = 'a person walks forward'


def _run(*args, timeout=600):
    cmd = [PYTHON, SCRIPT, *args]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return result


class TestCLIHelp:
    def test_main_help(self):
        r = _run('--help', timeout=900)
        assert r.returncode == 0
        assert 'Usage' in r.stdout

    def test_generate_subcommand_help(self):
        r = _run('generate', '--help', timeout=900)
        assert r.returncode == 0
        assert '--model' in r.stdout
        assert '--prompt' in r.stdout

    def test_generate3_subcommand_help(self):
        r = _run('generate3', '--help', timeout=900)
        assert r.returncode == 0
        assert '--ae_layer' in r.stdout

    def test_eval_subcommand_help(self):
        r = _run('eval', '--help', timeout=900)
        assert r.returncode == 0
        assert '--benchmark_name' in r.stdout or '--prompt' in r.stdout

    def test_command_subcommand_help(self):
        r = _run('command', '--help', timeout=900)
        assert r.returncode == 0


@pytest.mark.integration
class TestCLIGenerate:
    def test_generate_creates_video(self, tmp_path):
        save_dir = tmp_path / 'out'
        r = _run(
            'generate',
            '--model', MODEL,
            '--prompt', PROMPT,
            '--save_dir', str(save_dir),
            timeout=600,
        )
        assert r.returncode == 0, f'stderr: {r.stderr}'
        mp4_files = list(save_dir.glob('*.mp4'))
        assert len(mp4_files) == 1

    def test_generate_save_npy(self, tmp_path):
        save_dir = tmp_path / 'out'
        r = _run(
            'generate',
            '--model', MODEL,
            '--prompt', PROMPT,
            '--save_dir', str(save_dir),
            '--save_npy',
            timeout=600,
        )
        assert r.returncode == 0, f'stderr: {r.stderr}'
        npy_files = list(save_dir.glob('*.npy'))
        assert len(npy_files) == 1

    def test_generate3_ae(self, tmp_path):
        save_dir = tmp_path / 'out'
        r = _run(
            'generate3',
            '--model', MODEL,
            '--prompt', 'a person walks backward and raising his hands',
            '--ae', 'raising',
            '--ae_layer', '5',
            '--batch', '1',
            '--save_dir', str(save_dir),
            timeout=600,
        )
        assert r.returncode == 0, f'stderr: {r.stderr}'

    def test_generate_missing_model_fails(self):
        r = _run(
            'generate',
            '--model', 'models/does_not_exist/model.pt',
            '--prompt', PROMPT,
            timeout=30,
        )
        assert r.returncode != 0

    def test_generate_missing_prompt_fails(self):
        r = _run(
            'generate',
            '--model', MODEL,
            timeout=30,
        )
        assert r.returncode != 0
