"""Train from scratch, verify the resumed updates, then check INT4 inference."""

import subprocess
import sys
from argparse import ArgumentParser
from pathlib import Path

import lignax
import numpy as np

from rhizome_starter.evaluate import accuracy, batches, check_equal, logits, run
from rhizome_starter.models import Classifier
from rhizome_starter.quantize import prepare, reload_model
from rhizome_starter.train import fit


def experiment(path, local=None):
    command = [sys.executable, __file__, "--pause", str(path / "checkpoint")]
    if local:
        command.extend(["--data", str(local)])
    subprocess.run(command, check=True)
    resumed = fit(resume=path / "checkpoint", local=local)
    full = fit(local=local)
    check_equal((full.model, full.state), (resumed.model, resumed.state))
    n = len(resumed.losses)
    assert resumed.records == full.records[-len(resumed.records) :]
    np.testing.assert_allclose(full.losses[-n:], resumed.losses, rtol=1e-5, atol=1e-6)
    valid = batches("screen", local=local)
    converted = lignax.convert(prepare(resumed.model))
    loaded, size = reload_model(path / "int4", converted, Classifier())
    check_equal(logits(converted, valid), logits(loaded, valid))
    return {
        "trainable": full.parameters,
        "loss": full.losses,
        "updates": int(full.state.counters.successful_update),
        "float_accuracy": accuracy(full.model, valid),
        "int4_accuracy": accuracy(loaded, valid),
        "bytes": size,
    }


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--pause", type=Path)
    parser.add_argument("--data", type=Path)
    args, remaining = parser.parse_known_args()
    if args.pause:
        fit(save_at=args.pause, local=args.data)
    else:
        sys.argv[1:] = remaining
        run(lambda path: experiment(path, args.data))
