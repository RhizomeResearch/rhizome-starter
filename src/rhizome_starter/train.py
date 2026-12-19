"""Use the same plan boundary for classifier, adapter and retrieval experiments."""

from dataclasses import dataclass
from typing import Any

import auxinax
import auxinax.training as axt
import equinox as eqx
import jax
import jax.numpy as jnp
import meristax.quantize as mxq
import meristax.training as mxt
import numpy as np
from meristax.core.ops import softmax_cross_entropy_with_integer_labels

from . import checkpoint
from .data import epoch
from .models import Classifier


def classification(model, state, key, batch):
    logits = mxq.call_resolved(model, lambda m: jax.vmap(m)(batch["image"]))
    losses = softmax_cross_entropy_with_integer_labels(logits, batch["label"])
    mask = batch["padding_mask"]
    return jnp.where(mask, losses, 0).sum() / jnp.maximum(mask.sum(), 1), state


@dataclass
class Run:
    model: Any
    state: axt.TrainState
    losses: list[float]
    records: list[int]
    parameters: int
    state_bytes: int


def fit(
    model=None,
    *,
    loss=classification,
    spec: mxt.TrainableSpec | None = None,
    optimizer="adamw",
    save_at=None,
    resume=None,
    local=None,
    accumulation=1,
    compressed=False,
    qat=False,
):
    """Train a fresh classifier by default, or select parameters on a supplied model."""
    if model is None:
        model = Classifier()
    cursor = None
    if resume:
        model, cursor = checkpoint.read(resume, model)
    stream = epoch(paired=loss is not classification, state=cursor, local=local)
    cursor = stream.state
    if cursor.total_batches % accumulation:
        raise ValueError("This example requires complete accumulation windows")
    plan: mxt.TrainingPlan = mxt.prepare_training(
        model, trainable=spec or mxt.TrainableSpec(mode="full")
    )
    builder = {"adamw": axt.adamw_from_plan, "muon": axt.muon_adam_from_plan}[optimizer]
    bundle = builder(
        plan,
        total_steps=cursor.total_batches // accumulation,
        base_lr=0.03,
        schedule="constant",
        accumulation_steps=accumulation,
        weight_decay=0.0,
        group_rules=axt.qat_group_rules(scale_lr_multiplier=0.5) if qat else (),
        state_quantization=axt.StateQuantizationConfig(
            enabled=True, codec=auxinax.CompandedCodec(group_size=16, min_size=128)
        )
        if compressed
        else None,
    )
    params = plan.trainable
    state = axt.init_train_state(bundle, params, rng_seed=123)
    if resume:
        state = checkpoint.restore(resume, bundle, state)
    step = axt.make_train_step(loss, bundle)

    @eqx.filter_jit
    def update(params, state, frozen, raw, run_key):
        ready = stream.bundle.device_transform(raw, run_key)
        return (
            step(params, state, frozen, ready),
            ready["global_record_index"],
            ready["padding_mask"],
        )

    # Exercise restoration with an unfinished window when accumulating.
    pause_after = 1 if accumulation > 1 else cursor.total_batches // 2
    losses, indices = [], []
    with stream.bundle.iter_device() as batches:
        for raw in batches:
            (params, state, info), ids, valid = update(
                params, state, plan.frozen, raw, stream.bundle.run_key
            )
            if not np.isfinite(float(info.value)) or not bool(info.grads_finite):
                raise FloatingPointError("Nonfinite training window")
            losses.append(float(info.value))
            indices.extend(np.asarray(ids)[np.asarray(valid)].tolist())
            cursor = cursor.with_next_batch(cursor.next_batch + 1)
            if save_at and cursor.next_batch == pause_after:
                checkpoint.save(save_at, plan.combine(params), bundle, state, cursor)
                break
    return Run(
        plan.combine(params),
        state,
        losses,
        indices,
        sum(a.size for a in jax.tree.leaves(params)),
        sum(a.nbytes for a in jax.tree.leaves(state) if eqx.is_array(a)),
    )
