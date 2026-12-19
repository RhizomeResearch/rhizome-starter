# Rhizome starter

Train a small image classifier from scratch, resume in another process, then check a quantized model after reload. The same input, training and evaluation code supports paired retrieval, adapters and optimizer experiments. Use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

## Run locally

The current candidate lock points at four wheels in `.wheels/`. Place `xylax`, `meristax`, `auxinax` and `lignax` next to this checkout and run

```sh
python ci/qualify.py local --build-only
uv sync --locked --find-links .wheels
export JAX_PLATFORMS=cpu
uv run --no-sync python examples/train_and_resume.py
```

If you already installed a candidate, run `python ci/qualify.py local` in place of the first two commands. It rebuilds and reinstalls all four libraries even when their versions are unchanged, then runs the full CPU suite.

With a released PyPI lock, replace the first two commands with `uv sync --locked`. For a standalone checkout, `python ci/qualify.py main` downloads, builds and tests the four GitLab main revisions. See `.wheels/qualification.json` for their identities. Dependency setup needs network access. The experiments themselves use offline fixtures.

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

Use `uv run --no-sync pytest -q` for the suite. To exercise data sharding run `XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run --no-sync pytest -q tests/test_training.py -k device_batch`. These checks cover CPU correctness. Measure accuracy, throughput and peak memory separately on representative data and hardware. Keep local data and outputs out of version control.

## Bring an agent

Use [the integration skill](https://docs.rhizome-labs.com/agent-skills.md) with `npx skills add RhizomeResearch/skills --skill rhizome` once the mirror is live, or `npx skills add ../skills --skill rhizome` with a sibling distribution checkout. Run `uvx library-skills scan --json` to inspect the installed packages.

## Release checks

GitLab is authoritative. The GitHub template mirror is `RhizomeResearch/rhizome-starter`. Check its revision against the GitLab tag before sharing it. A scheduled `latest` job proposes a PyPI-only lock for review. Tags require a passing `locked` suite. A library pipeline submits its verified wheel to `candidate` alongside three builds from `main` by default. Grant the starter job token read access to verified library artifacts in the upstream projects. No credentials belong in this template.

When Meristax and Auxinax change together, set `MERISTAX_REF` and `AUXINAX_REF` to their full GitLab commit hashes on the starter's candidate-lock pipeline. Use the same `AUXINAX_REF` in the Meristax pipeline and `MERISTAX_REF` in the Auxinax pipeline. Each non-tag pipeline forwards its peer's pinned commit to the starter. The verified wheel always supplies the candidate library. Check the commits in `.wheels/qualification.json`. Once both changes land, rerun without pins to qualify the default branches.
