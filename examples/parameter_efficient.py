"""Compare head, selected biases and rank-two adapter training."""

import meristax.training as mxt
import numpy as np

from rhizome_starter.evaluate import accuracy, batches, check_equal, run
from rhizome_starter.quantize import adapter
from rhizome_starter.train import fit


def experiment(path):
    base = fit().model
    batch = batches("screen")
    head = fit(base, spec=mxt.TrainableSpec(mode="head"))
    check_equal(base.features, head.model.features)
    partial = fit(
        base,
        spec=mxt.TrainableSpec(
            mode="surgical",
            target=mxt.TargetSpec(tags_any=("bias",)),
            train_head=True,
        ),
    )
    check_equal(base.features.weight, partial.model.features.weight)
    assert partial.parameters == head.parameters + base.features.bias.size
    adapted = adapter(base, path / "adapter", batch)
    for original, layer in (
        (base.features, adapted.model.features),
        (base.head, adapted.model.head),
    ):
        check_equal(original, layer.base)
        # Meristax initializes the B factor to zero on each projection.
        assert np.any(layer.lora_B)
    return {
        name: {
            "trainable": r.parameters,
            "updates": int(r.state.counters.successful_update),
            "state_bytes": r.state_bytes,
            "accuracy": accuracy(r.model, batch),
        }
        for name, r in [("head", head), ("partial", partial), ("lora", adapted)]
    }


if __name__ == "__main__":
    run(experiment)
