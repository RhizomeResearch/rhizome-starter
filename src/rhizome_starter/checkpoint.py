"""Bind replay, model and optimizer to the same consumed batch."""

from hashlib import sha256

import auxinax.finetune as axft
import equinox as eqx
from xylax.core.replay import ReplayState

LIMITS = axft.ArrayCheckpointLimits(
    max_manifest_bytes=2_000_000,
    max_arrays=512,
    max_shards=2048,
    max_array_bytes=1_000_000,
    max_total_bytes=10_000_000,
)


def identity(path):
    return sha256(
        (path / "model.eqx").read_bytes() + (path / "cursor.json").read_bytes()
    ).hexdigest()


def save(path, model, bundle, state, cursor):
    path.mkdir(parents=True)
    eqx.tree_serialise_leaves(path / "model.eqx", model)
    (path / "cursor.json").write_text(cursor.to_json())
    (path / "updates").write_text(str(int(state.counters.successful_update)))
    saved = axft.make_step_state_checkpoint(
        bundle, state, model_checkpoint_id=identity(path)
    )
    axft.save_array_state_checkpoint(path / "training.axarr", saved, limits=LIMITS)


def read(path, model):
    return (
        eqx.tree_deserialise_leaves(path / "model.eqx", model),
        ReplayState.from_json((path / "cursor.json").read_text()),
    )


def restore(path, bundle, initial):
    model_id = identity(path)
    restored = axft.load_array_state_checkpoint(
        path / "training.axarr",
        bundle,
        limits=LIMITS,
        template=axft.make_step_state_checkpoint(
            bundle, initial, model_checkpoint_id=model_id
        ),
        model_checkpoint_id=model_id,
        applied_updates=int((path / "updates").read_text()),
    )
    return axft.step_state_from_checkpoint(restored)
