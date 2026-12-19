"""Compare head, selected biases and rank-two adapter training."""

import meristax.finetune as mxft

from rhizome_starter.evaluate import accuracy, batches, check_equal, run
from rhizome_starter.quantize import adapter
from rhizome_starter.train import fit


def experiment(path):
    base = fit().model
    batch = batches("screen")
    head = fit(base, spec=mxft.TrainableSpec(mode="head"))
    check_equal(base.features, head.model.features)
    partial = fit(
        base,
        spec=mxft.TrainableSpec(
            mode="surgical",
            target=mxft.TargetSpec(tags_any=("bias",)),
            train_head=True,
        ),
    )
    check_equal(base.features.weight, partial.model.features.weight)
    assert partial.parameters == head.parameters + base.features.bias.size
    adapted = adapter(base, path / "adapter", batch)
    return {
        name: {
            "trainable": r.parameters,
            "state_bytes": r.state_bytes,
            "accuracy": accuracy(r.model, batch),
        }
        for name, r in [("head", head), ("partial", partial), ("lora", adapted)]
    }


if __name__ == "__main__":
    run(experiment)
