"""Multi-positive retrieval with independent row and token masks."""

from hashlib import sha256
from io import BytesIO

import equinox as eqx
import jax
import jax.numpy as jnp
import lignax
import meristax.quantize as mxq
import numpy as np

from .evaluate import batches, check_equal
from .models import Towers
from .train import fit


def embed(model, batch):
    return mxq.call_resolved(
        model,
        lambda m: jax.vmap(m)(
            batch["image"], batch["input_ids"], batch["attention_mask"]
        ),
    )


def contrastive(model, state, key, batch):
    images, text = embed(model, batch)
    valid = batch["padding_mask"]
    labels = batch["label"]
    positive = (labels[:, None] == labels[None, :]) & valid[None, :]
    targets = positive / jnp.maximum(positive.sum(1, keepdims=True), 1)

    def direction(scores):
        log_probs = jax.nn.log_softmax(jnp.where(valid[None, :], scores, -1e9))
        return -jnp.where(valid[:, None], targets * log_probs, 0).sum() / jnp.maximum(
            valid.sum(), 1
        )

    scores = images @ text.T / 0.1
    return (direction(scores) + direction(scores.T)) / 2, state


def recall(scores, query_ids, gallery_ids, k):
    order = np.argsort(-np.asarray(scores), axis=1, kind="stable")[:, :k]
    return float(
        (np.asarray(gallery_ids)[order] == np.asarray(query_ids)[:, None])
        .any(axis=1)
        .mean()
    )


def metrics(images, text, labels):
    if images.shape != text.shape or len(labels) != len(images):
        raise ValueError("Incompatible gallery dimension or record count")
    scores = images @ text.T
    return {
        f"{direction}@{k}": recall(s, labels, labels, k)
        for direction, s in (("image", scores), ("text", scores.T))
        for k in (1, 5)
    }


def gallery_id(model, batch):
    buffer = BytesIO()
    eqx.tree_serialise_leaves(buffer, model.text)
    digest = sha256(buffer.getvalue())
    for key in ("input_ids", "attention_mask", "label"):
        digest.update(np.asarray(batch[key]).tobytes())
    return digest.hexdigest()


def load_gallery(path, expected_id):
    with np.load(path, allow_pickle=False) as gallery:
        if str(gallery["identity"]) != expected_id:
            raise ValueError("Text encoder or gallery records changed")
        return gallery["vectors"]


def experiment(path):
    model = Towers()
    first = fit(model, loss=contrastive, save_at=path / "checkpoint")
    resumed = fit(model, loss=contrastive, resume=path / "checkpoint")
    full = fit(model, loss=contrastive)
    check_equal((full.model, full.state), (resumed.model, resumed.state))
    assert first.records + resumed.records == full.records
    batch = batches("final", paired=True)
    labels = batch["label"]
    images, text = embed(full.model, batch)
    gallery = path / "text.npz"
    identity = gallery_id(full.model, batch)
    np.savez(gallery, identity=identity, vectors=np.asarray(text))
    report = {"gallery_id": identity, "baseline": metrics(images, text, labels)}
    for tower in ("visual", "text", "both"):
        quant = full.model
        for name in ("visual", "text"):
            if tower in (name, "both"):
                layer = getattr(quant, name)
                plan = mxq.weight_plan(
                    layer, lignax.presets.w4_per_channel, min_in_features=16
                )
                converted = lignax.convert(lignax.prepare(layer, plan))
                quant = eqx.tree_at(
                    lambda m, name=name: getattr(m, name), quant, converted
                )
        from .quantize import reload_model

        restored, size = reload_model(path / tower, quant, Towers())
        q_image, q_text = embed(restored, batch)
        check_equal((q_image, q_text), embed(quant, batch))
        report[tower] = {"bytes": size, **metrics(q_image, q_text, labels)}
        if tower == "both":
            report["frozen_text_gallery"] = metrics(
                q_image, load_gallery(gallery, gallery_id(full.model, batch)), labels
            )
    return report
