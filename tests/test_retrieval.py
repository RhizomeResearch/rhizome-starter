import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rhizome_starter.data import epoch
from rhizome_starter.models import Towers
from rhizome_starter.retrieval import contrastive, embed, metrics, recall


def test_pair_alignment_gradients_and_token_mask():
    e = epoch(paired=True)
    with e.bundle.iter_ready() as it:
        batch = next(it)
        assert np.array_equal(batch["input_ids"][:, 1], batch["label"] + 1)
        np.testing.assert_array_equal(batch["label"], batch["global_record_index"] % 4)
        model = Towers()
        a, b = embed(model, batch)
        np.testing.assert_allclose(jnp.linalg.norm(a, axis=1), 1, atol=1e-5)
        altered = dict(
            batch, input_ids=jnp.where(batch["attention_mask"], batch["input_ids"], 13)
        )
        np.testing.assert_allclose(b, embed(model, altered)[1])
        grads = jax.grad(lambda m: contrastive(m, None, None, batch)[0])(model)
        for tower in (grads.visual, grads.text):
            assert np.isfinite(tower.weight).all() and np.any(tower.weight)


def test_repeated_positives_and_ranking():
    scores = np.array([[0, 1, 3], [2, 1, 0]])
    assert recall(scores, [0, 1], [0, 1, 0], 1) == 0.5
    assert recall(scores, [0, 1], [0, 1, 0], 2) == 1
    assert metrics(jnp.eye(3), jnp.eye(3)[jnp.array([0, 2, 1])], jnp.arange(3))[
        "text@1"
    ] == pytest.approx(1 / 3)
    with pytest.raises(ValueError, match="gallery"):
        metrics(jnp.eye(2), jnp.eye(3), jnp.arange(2))


def test_gallery_identity_binds_inputs_and_tower(tmp_path):
    import equinox as eqx

    from rhizome_starter.retrieval import gallery_id, load_gallery

    model = Towers()
    batch = {
        "input_ids": np.array([[5, 1]]),
        "attention_mask": np.ones((1, 2), bool),
        "label": np.array([0]),
    }
    path = tmp_path / "text.npz"
    np.savez(path, identity=gallery_id(model, batch), vectors=np.ones((1, 16)))
    changed = eqx.tree_at(lambda m: m.text.bias, model, model.text.bias + 1)
    with pytest.raises(ValueError, match="encoder"):
        load_gallery(path, gallery_id(changed, batch))
    with pytest.raises(ValueError, match="records"):
        load_gallery(path, gallery_id(model, dict(batch, label=np.array([1]))))
