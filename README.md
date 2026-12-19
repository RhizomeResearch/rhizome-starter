# Rhizome starter

Train a small image classifier, resume in another process, then check a quantized model after reload. The same input, training and evaluation code supports paired retrieval, adapters and optimizer experiments. Use Python 3.12 or 3.13 and [uv](https://docs.astral.sh/uv/).

## Run locally

The current candidate lock points at four wheels in `.wheels/`. Place `xylax`, `meristax`, `auxinax` and `lignax` next to this checkout and run

```sh
python ci/qualify.py local --build-only
uv sync --locked --find-links .wheels
export JAX_PLATFORMS=cpu
uv run --no-sync python examples/train_and_resume.py
```

With a released PyPI lock, replace the first two commands with `uv sync --locked`. To build and test the sibling repositories in one command use `python ci/qualify.py local`. For a standalone checkout, `python ci/qualify.py main` downloads, builds and tests the four GitLab main revisions. See `.wheels/qualification.json` for their identities. Dependency setup needs network access. The experiments themselves use offline fixtures.

## Make it your own

Each run writes a fresh directory under `outputs/` with metrics and any artifacts. Override it with `--output DIRECTORY`. Start at [the input adapter](src/rhizome_starter/data.py), [the model](src/rhizome_starter/models.py) and [the training loop](src/rhizome_starter/train.py). The default four-color task has 30 training examples, two padded rows and four optimizer updates. For local data pass `--data DIRECTORY` to the classifier. Supply `train.npz` and `screen.npz` with uint8 `images` of shape `[N,16,16,3]` and integer `labels` of shape `[N]` in 0 through 3. Provide at least 16 training rows and one screening row. Use distinct examples for each split.

| Run with `uv run --no-sync python` | What to check in `metrics.json` |
| --- | --- |
| [examples/train_and_resume.py](examples/train_and_resume.py) | Uninterrupted losses, update count, accuracy before and after INT4 reload |
| [examples/multimodal_retrieval.py](examples/multimodal_retrieval.py) | Bidirectional recall at 1 and 5, tower-specific quantization, frozen gallery identity |
| [examples/quantized_recovery.py](examples/quantized_recovery.py) | Artifacts under 8,192 bytes within five accuracy points of float, one final evaluation |
| [examples/parameter_efficient.py](examples/parameter_efficient.py) | Head, head plus bias and rank-two LoRA parameter counts |
| [examples/optimizer_comparison.py](examples/optimizer_comparison.py) | Successful steps, loss and state bytes for AdamW, Muon/Adam and compressed AdamW |

Use `uv run --no-sync pytest -q` for the suite. To exercise data sharding run `XLA_FLAGS=--xla_force_host_platform_device_count=4 uv run --no-sync pytest -q tests/test_training.py -k device_batch`. These checks cover CPU correctness. Measure accuracy, throughput and peak memory separately on representative data and hardware. Keep local data and outputs out of version control.

## Bring an agent

Use [the integration skill](https://docs.rhizome-labs.com/agent-skills.md) with `npx skills add RhizomeResearch/skills --skill rhizome` once the mirror is live, or `npx skills add ../skills --skill rhizome` with a sibling distribution checkout. Run `uvx library-skills scan --json` to inspect the installed packages.

## Release checks

GitLab is authoritative. The GitHub template mirror is `RhizomeResearch/rhizome-starter`. Check its revision against the GitLab tag before sharing it. A scheduled `latest` job proposes a PyPI-only lock for review. Tags require a passing `locked` suite. A library pipeline submits its verified wheel to `candidate` alongside three main builds. Grant the starter job token read access to verified library artifacts in the upstream projects. No credentials belong in this template.
