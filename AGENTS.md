# AGENTS.md

Guidance for agents and developers working in this repository.

## Repository Overview

This repo is an MDM Sandbox for text-to-motion generation. The main inference workflow uses a pretrained HumanML3D motion diffusion model and can optionally apply the project method: Attend-and-Excite optimization over cross-attention during the reverse diffusion process.

Important paths:

- `tests/simple_generation.py` - preferred local CLI for quick generation, AE runs, and evaluation.
- `sample/generate.py` - lower-level generation pipeline helpers.
- `model/attend_excite_utils.py` - Attend-and-Excite optimization logic.
- `model/mdm_base.py` - core MDM model implementation and attention-storing decoder variants.
- `models/ofir_decoder/` - local checkpoint directory used by tests and examples.
- `body_models/smpl/SMPL_NEUTRAL.pkl` - required SMPL body model file.
- `dataset/HumanML3D/Mean.npy` and `dataset/HumanML3D/Std.npy` - required HumanML3D normalization files.

Run commands from the repository root unless stated otherwise.

## Installation

### Recommended Local Workflow

This checkout is set up to run with `uv` and a project-local `.venv` using Python 3.12. Use this workflow when the environment already exists:

```bash
uv run python <script>
uv run pytest tests/ -v -m "not integration"
```

For a fresh `uv` environment, install a PyTorch build that matches the machine's CUDA driver first, then install the repo dependencies:

```bash
uv venv --python 3.12
source .venv/bin/activate

# Pick the PyTorch index URL for the local CUDA version.
uv pip install torch torchvision torchaudio

uv pip install -r requirements.txt
uv pip install click einops matplotlib scipy scikit-learn spacy tqdm transformers wandb pytest ruff gdown
python -m spacy download en_core_web_sm
```

Generation uses `.cuda()` directly, so a CUDA-capable GPU and CUDA-enabled PyTorch install are required.

Check CUDA:

```bash
uv run python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
```

### Original Conda Workflow

The upstream MDM setup is still available:

```bash
conda env create -f environment.yml
conda activate mdm
python -m spacy download en_core_web_sm
pip install git+https://github.com/openai/CLIP.git
```

Install system `ffmpeg` before rendering MP4s:

```bash
sudo apt update
sudo apt install ffmpeg
```

### Required Assets

Before generation, verify these files exist:

```bash
test -f body_models/smpl/SMPL_NEUTRAL.pkl
test -f dataset/HumanML3D/Mean.npy
test -f dataset/HumanML3D/Std.npy
test -f models/ofir_decoder/model000430000.pt
test -f models/ofir_decoder/args.json
```

If external dependencies are missing, use:

```bash
bash prepare/download_dependencies.sh
```

That script downloads SMPL, GloVe, and text-to-motion evaluator assets. It does not download every pretrained MDM checkpoint; place model checkpoints in a directory containing both the `.pt` file and its matching `args.json`.

## Running the Code

### Baseline Motion Generation

Generate one MP4 and optionally save the raw generated motion tensor:

```bash
uv run python tests/simple_generation.py generate \
  --model models/ofir_decoder/model000430000.pt \
  --prompt "a person walks forward" \
  --save_dir out/baseline_walk_forward \
  --save_npy
```

The output is written under `--save_dir` as an `.mp4`; `--save_npy` also writes an `.npy` tensor.

### Batch Generation

Use `generate3` to render multiple stochastic samples for the same prompt:

```bash
uv run python tests/simple_generation.py generate3 \
  --model models/ofir_decoder/model000430000.pt \
  --prompt "a person is jumping while boxing" \
  --batch 3 \
  --save_dir out/jumping_boxing
```

### Predefined Sample Motions

`tests/simple_generation.py command` runs entries from the built-in `COMMANDS` list. Useful indices:

- `0` - sits down while drinking from a cup.
- `8` - jumps while boxing.
- `9` - walks backwards while raising hands.
- `10` - dances salsa while stumbling and falling down.
- `19` - applies AE to `raising` for the backwards-walking prompt.
- `23` - applies AE to `waving` for the half-circle walking prompt.

Example:

```bash
uv run python tests/simple_generation.py command \
  --model models/ofir_decoder/model000430000.pt \
  --index 19 \
  --batch 1 \
  --save_dir out/command_19_ae_raising
```

Good free-form prompts to test:

```text
a person walks forward
a person walks backwards while raising his hands up
a person is jumping while boxing
a person dancing salsa while stumbling and falling down
a person squat while clapping his hands
a person walks in half a circle while waving hello
```

## Applying Our Method

The project method is Attend-and-Excite for motion diffusion. It optimizes the current diffusion latent for selected timesteps so the model's cross-attention focuses on a chosen prompt token. Use this when a generated motion ignores or weakly expresses a specific action word.

Use `generate3` with these AE options:

- `--ae` - token to emphasize. It should appear in the prompt, for example `raising`, `boxing`, `waving`, `clapping`.
- `--ae_layer` - transformer attention layer to optimize.
- `--ae_steps` - Adam optimization steps per selected diffusion timestep.
- `--step_size` - AE optimizer step size.
- `--apply_ae_steps` - diffusion timestep cutoff for applying AE.
- `--batch` - number of samples rendered for the prompt.

Example AE run:

```bash
uv run python tests/simple_generation.py generate3 \
  --model models/ofir_decoder/model000430000.pt \
  --prompt "a person walks backwards while raising his hands up" \
  --ae raising \
  --ae_layer 5 \
  --ae_steps 12 \
  --step_size 0.01 \
  --apply_ae_steps 47 \
  --batch 1 \
  --save_dir out/ae_raising
```

Compare against the baseline with the same prompt:

```bash
uv run python tests/simple_generation.py generate \
  --model models/ofir_decoder/model000430000.pt \
  --prompt "a person walks backwards while raising his hands up" \
  --seed 1304 \
  --save_dir out/baseline_raising
```

For evaluation-style runs, use:

```bash
uv run python tests/simple_generation.py eval \
  --model models/ofir_decoder/model000430000.pt \
  --prompt "a person walks backwards while raising his hands up" \
  --ae raising \
  --ae_layer 5 \
  --ae_steps 12 \
  --step_size 0.01 \
  --apply_ae_steps 47 \
  --batch 3 \
  --offline \
  --save_dir out/eval_ae_raising
```

## Tests and Quality Checks

Fast tests without GPU-heavy integration cases:

```bash
uv run pytest tests/ -v -m "not integration"
```

CLI integration tests require CUDA and the local model checkpoint:

```bash
uv run pytest tests/test_simple_generation_cli.py -v -m integration
```

Lint and format:

```bash
uv run ruff check .
uv run ruff format .
```

## Implementation Notes

- Keep generated outputs under `out/` or another explicit output directory.
- Do not assume CPU inference works; the current generation path calls `.cuda()`.
- Keep checkpoint directories paired with their original `args.json`; model creation reads that file.
- Prefer `tests/simple_generation.py` for quick experiments and documentation examples.
- Prefer `sample/generate.py`, `utils/model_util.py`, and `model/attend_excite_utils.py` when modifying the generation or AE pipeline.
