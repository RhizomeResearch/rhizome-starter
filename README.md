# Rhizome starter

Train a small image classifier from scratch, resume in another process, then check a quantized model after reload. The same input, training and evaluation code supports paired retrieval, adapters and optimizer experiments.

## Run locally

To start a new project, select **Use this template** on [GitHub](https://github.com/RhizomeResearch/rhizome-starter)
and clone the new repository. To follow the [training journeys](https://docs.rhizome-labs.com/journeys/), you can
also clone this repository directly.

With Nix and [devenv](https://devenv.sh/), run `devenv shell` from the repository root. If you use direnv, review
`.envrc` and run `direnv allow` once for automatic shell activation. The shell provides Python 3.12, uv and the native
libraries for JAX. Without Nix, use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

Install the locked PyPI releases and run the first example. The default install needs no CUDA packages.
Dependency setup needs network access. The experiments use offline fixtures.

```sh
uv sync --locked
uv run --no-sync python examples/train_and_resume.py
```

### NVIDIA GPUs

On Linux x86_64 or aarch64 with a [CUDA 13 compatible GPU and driver](https://docs.jax.dev/en/latest/installation.html#nvidia-gpu),
use the `cuda` extra. On NixOS the shell exposes the host driver via `/run/opengl-driver/lib`. If you previously
exported `JAX_PLATFORMS=cpu`, run `unset JAX_PLATFORMS` to restore automatic selection. Check that JAX sees a GPU
before starting a training run.

```sh
uv sync --locked --extra cuda
uv run --no-sync python -c "import jax; print(jax.devices('gpu'))"
```

Use `uv run --no-sync` for examples to keep the installed extras. A plain `uv sync --locked` restores the default install.

### Test the installed stack

After setup, `devenv test` runs the CPU suite against the packages in `.devenv/state/venv`. CI and
`ci/qualify.py` also select CPU explicitly. To check local library changes, place `xylax`, `meristax`, `auxinax`
and `lignax` next to this checkout and run `python ci/qualify.py local`. To test the GitLab default branches, run
`python ci/qualify.py main`. Both commands install the selected wheels and record them in `.wheels/qualification.json`.

## Train from scratch or adapt a model

[The training loop](src/rhizome_starter/train.py) starts with a randomly initialized `Classifier` when you call `fit()`.
It uses `meristax.training.prepare_training` with `TrainableSpec(mode="full")` to select both linear layers and their biases.
Auxinax builds AdamW from the resulting `TrainingPlan`. Its `init_train_state` and `make_train_step` functions use that
same parameter tree. Check for 852 trainable values and four successful updates on the CPU fixture.

To reuse the trained classifier, run `uv run --no-sync python examples/parameter_efficient.py`. Each arm starts from
the same base and gets a new optimizer state. The head has 68 trainable values. Including the feature bias adds 16.
[The LoRA helper](src/rhizome_starter/quantize.py) inserts rank-two factors into both projections before preparing
the plan. It trains 168 values, saves the delta and checks the reloaded logits. The example verifies that the
base layers stay frozen and the initially zero factors change.

## Make it your own

Each run writes a fresh directory under `outputs/` with metrics and any artifacts. Override it with `--output DIRECTORY`. Start at [the input adapter](src/rhizome_starter/data.py), [the model](src/rhizome_starter/models.py) and [the training loop](src/rhizome_starter/train.py). The default four-color task has 30 training examples, two padded rows and four optimizer updates. For local data pass `--data DIRECTORY` to the classifier. Supply `train.npz` and `screen.npz` with uint8 `images` of shape `[N,16,16,3]` and integer `labels` of shape `[N]` in 0 through 3. Provide at least 16 training rows and one screening row. Use distinct examples for each split.

| Run with `uv run --no-sync python` | What to check in `metrics.json` |
| --- | --- |
| [examples/train_and_resume.py](examples/train_and_resume.py) | Full-model trainable count, uninterrupted losses, update count, accuracy before and after INT4 reload |
| [examples/multimodal_retrieval.py](examples/multimodal_retrieval.py) | Bidirectional recall at 1 and 5, tower-specific quantization, frozen gallery identity |
| [examples/quantized_recovery.py](examples/quantized_recovery.py) | Artifacts under 8,192 bytes within five accuracy points of float, one final evaluation |
| [examples/parameter_efficient.py](examples/parameter_efficient.py) | Head, head plus bias and rank-two LoRA parameter counts and successful updates |
| [examples/optimizer_comparison.py](examples/optimizer_comparison.py) | Successful steps, loss and state bytes for AdamW, Muon/Adam and compressed AdamW |

Run the CPU suite and the four-device sharding check directly with

```sh
JAX_PLATFORMS=cpu uv run --no-sync pytest -q
JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run --no-sync pytest -q tests/test_training.py -k device_batch
```

Measure accuracy, throughput and peak memory separately on representative data and hardware. Keep local data and outputs out of version control.

## Bring an agent

Install [the integration skill](https://docs.rhizome-labs.com/agent-skills) from your project root with `npx skills add RhizomeResearch/skills --skill rhizome`. Run `uvx library-skills scan --json` to inspect skills included in the installed Python packages.

## Release checks

GitLab is authoritative. The weekly schedule tests the four upstream default branches on Python 3.12 and 3.13.
Its `latest` job tests an upgraded PyPI lock and saves `uv.lock` for review. Tags require a passing `locked` suite.
A library pipeline submits its verified wheel to `candidate` alongside three builds from `main` by default.
Grant the starter job token read access to verified library artifacts in the upstream projects. No credentials belong in this template.

When Meristax and Auxinax change together, set `MERISTAX_REF` and `AUXINAX_REF` to their full GitLab commit hashes on the starter's candidate-lock pipeline. Use the same `AUXINAX_REF` in the Meristax pipeline and `MERISTAX_REF` in the Auxinax pipeline. Each non-tag pipeline forwards its peer's pinned commit to the starter. The verified wheel always supplies the candidate library. Check the commits in `.wheels/qualification.json`. Once both changes land, rerun without pins to qualify the default branches.
