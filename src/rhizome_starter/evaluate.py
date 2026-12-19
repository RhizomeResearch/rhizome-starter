import json
import sys
from argparse import ArgumentParser
from pathlib import Path
from tempfile import mkdtemp

import jax
import jax.numpy as jnp
import meristax.quantize as mxq
import numpy as np

from .data import epoch


def batches(split, *, paired=False, local=None):
    stream = epoch(split, paired=paired, local=local)
    names = ["image", "label"]
    if paired:
        names.extend(["input_ids", "attention_mask"])
    with stream.bundle.iter_ready() as it:
        rows = [{k: b[k][b["padding_mask"]] for k in names} for b in it]
    return jax.tree.map(lambda *arr: jnp.concatenate(arr), *rows)


def logits(model, batch):
    return mxq.call_resolved(model, lambda m: jax.vmap(m)(batch["image"]))


def accuracy(model, batch):
    return float((logits(model, batch).argmax(-1) == batch["label"]).mean())


def check_equal(left, right):
    if jax.tree.structure(left) != jax.tree.structure(right):
        raise AssertionError("Different checkpoint structures")
    for a, b in zip(jax.tree.leaves(left), jax.tree.leaves(right), strict=True):
        if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
            np.testing.assert_array_equal(
                jax.random.key_data(a), jax.random.key_data(b)
            )
        elif jnp.issubdtype(a.dtype, jnp.inexact):
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(a, b)


def run(experiment):
    parser = ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    path = Path(mkdtemp(dir=args.output, prefix=Path(sys.argv[0]).stem + "-"))
    report = experiment(path)
    text = json.dumps(report, indent=2, allow_nan=False)
    (path / "metrics.json").write_text(text + "\n")
    print(path, text, sep="\n")
