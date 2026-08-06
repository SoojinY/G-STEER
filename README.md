# G-STEER

This repository contains the G-STEER code, prompts, experiment configs, split
manifest, and representative cached examples needed to inspect, validate, and
reproduce the G-STEER pipeline.

## Contents

- `codes/`: G-STEER data construction, training, inference, and coverage
  evaluation code.
- `prompts/`: prompts used by the retained G-STEER pipeline.
- `scripts/`: compact stage scripts and local validation helpers.
- `configs/`: SFT, GRPO, inference, and coverage settings.
- `examples/`: anonymized representative schemas, cached rollouts, cached
  coverage matches, and expected coverage metrics.
- `splits/`: redistributable combined test split ID manifest used by the experiments.
- `models/`: final G-STEER PEFT LoRA adapter tracked with Git LFS.

Baseline/comparator code and auxiliary judge-evaluation utilities are not
included in this release.

## PDR-Bench

The full benchmark is not bundled in this repository. Representative
anonymized examples are included under `examples/` for local validation.

PDR-Bench is available at:
https://huggingface.co/datasets/PersonalAILab/PersonalizedDeepResearchBench

For full data-construction runs that need benchmark personas, set `PDR_ROOT` to
a local PDR-Bench checkout or pass `PERSONA_FILE` directly.

The reported experiments used the union of the original development and test
IDs as the test set. This repository therefore provides a single
`splits/test_split_id_balanced.csv` manifest for heldout evaluation.

## Local Validation

The local cached validation paths do not require private environment variables,
the original repository path, GPU access, API keys, W&B, or the full PDR-Bench
dataset.

Run local validation:

```bash
bash scripts/validate_package.sh
```

By default, local validation writes temporary outputs under
`/tmp/gsteer_validation_outputs`. Set `GSTEER_VALIDATION_OUTPUT_DIR` to choose a
different location.

Or run individual checks:

```bash
python scripts/validate_examples.py
python scripts/mock_cached_inference.py
bash scripts/evaluate_coverage.sh cached
```

`GSTEER_ROOT` is optional. The scripts resolve the package root relative to
their own location.

## Main Scripts

```bash
bash scripts/prepare_targets.sh all
bash scripts/build_training_data.sh all
bash scripts/train_sft.sh all
bash scripts/train_grpo.sh epoch2
bash scripts/infer.sh
bash scripts/evaluate_coverage.sh cached
```

Each stage script also accepts a smaller substage, for example
`build_training_data.sh render` or `evaluate_coverage.sh embed`.

## GPU and Slurm Usage

The shell scripts are scheduler-neutral and can be run directly with `bash`.
For local or workstation runs, control visible GPUs with environment variables,
for example:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash scripts/train_sft.sh all
NUM_GPUS=1 bash scripts/train_grpo.sh epoch2
```

On Slurm clusters, request resources with `sbatch` instead of editing the
release scripts:

```bash
sbatch --gres=gpu:4 scripts/train_sft.sh all
sbatch --gres=gpu:1 scripts/train_grpo.sh epoch2
sbatch --gres=gpu:4 scripts/infer.sh
```

Set `RUN_TAG` to choose stable run/log names. If `RUN_TAG` is not set, scripts
use a UTC timestamp.

## Model Weights

The final G-STEER LoRA adapter is included under:

```text
models/gsteer-qwen3-8b-lora-slot-sft-grpo/
```

The adapter weight file is tracked with Git LFS. After cloning, run:

```bash
git lfs pull
```

The adapter is trained for the `Qwen/Qwen3-8B` base model. The base model
weights are not bundled and should be loaded from the model provider.

## Reproducing Weights

The repository supports reproducing the training pipeline and retraining a
method-compatible LoRA adapter when the required external resources are
available. Full retraining requires a local PDR-Bench checkout or equivalent
persona file, initial elicitation-target JSON files, API/model access for the
target, memory, and rollout-generation stages, the `Qwen/Qwen3-8B` base model,
and sufficient GPU resources.

Running `scripts/train_sft.sh` and `scripts/train_grpo.sh` writes retrained
adapters under `balanced/adapter/` by default.

Exact byte-identical LoRA weights are not guaranteed because the full model/API
generation pipeline and GPU training path include stochastic and
environment-dependent steps.

## Weight Tracking on GitHub

The released adapter weight is tracked with Git LFS. Generated checkpoints,
model caches, and retraining outputs remain ignored, including `balanced/`,
`results/`, `data/`, `models/*` other than the released adapter directory, and
common checkpoint formats.

GitHub blocks ordinary Git files larger than 100 MiB and warns above 50 MiB.
Use Git LFS for future model files instead of force-adding them to regular Git.

## Dependencies

Local cached validation works with Python 3.9+ and the standard library.
For model/API-dependent data construction, training, inference, and
embedding-based evaluation, install:

```bash
pip install -r requirements.txt
```
