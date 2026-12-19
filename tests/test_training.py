import jax
import jax.numpy as jnp
import numpy as np

from rhizome_starter.data import epoch
from rhizome_starter.models import Classifier
from rhizome_starter.train import classification, fit


def test_mask_excludes_padded_loss():
    model = Classifier()
    x = jnp.ones((2, 3, 16, 16))

    def loss(mask, label):
        return classification(
            model,
            None,
            None,
            {
                "image": x,
                "label": jnp.array([0, label]),
                "padding_mask": jnp.array(mask),
            },
        )[0]

    np.testing.assert_allclose(loss([True, False], 1), loss([True, False], 3))
    assert float(loss([False, False], 1)) == 0


def test_real_rows_and_accumulation():
    result = fit(accumulation=2)
    assert sorted(result.records) == list(range(30))
    assert int(result.state.counters.successful_update) == 2
    assert result.losses[-1] < result.losses[0]
    assert not np.array_equal(result.model.head.weight, Classifier().head.weight)


def test_device_batch():
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    mesh = jax.make_mesh((jax.device_count(),), ("data",), axis_types=(AxisType.Auto,))
    from xylax.jax.topology import topology_from_jax

    stream = epoch(topology=topology_from_jax(mesh, data_axis="data"))
    with stream.bundle.iter_device(
        sharding=NamedSharding(mesh, PartitionSpec("data"))
    ) as it:
        batch = next(it)
        assert len(batch["image"].addressable_shards) == jax.device_count()
        ready = jax.jit(stream.bundle.device_transform)(batch, stream.bundle.run_key)
        assert ready["image"].shape == (8, 3, 16, 16)


def test_rejected_window_does_not_count_as_update():
    import auxinax.finetune as axft
    import meristax.finetune as mxft

    from rhizome_starter.evaluate import check_equal

    plan = mxft.prepare_finetune(
        Classifier(), trainable=mxft.TrainableSpec(mode="full")
    )
    bundle = axft.adamw_from_plan(
        plan, total_steps=2, base_lr=0.01, schedule="constant", accumulation_steps=2
    )
    state = axft.init_finetune_step_state(bundle, plan.trainable, rng_seed=123)

    def loss(model, state, key, offset):
        x = model.head.bias[0]
        # At zero the primal is finite but the square-root derivative diverges.
        return jnp.sqrt(x - jax.lax.stop_gradient(x) + offset), state

    step = axft.make_finetune_update_step(loss, bundle)
    params = plan.trainable
    for offset in (1.0, 0.0):
        params, state, info = step(params, state, plan.frozen, jnp.array(offset))
        assert not bool(info.update_applied)
    assert bool(jnp.isfinite(info.value)) and not bool(info.grads_finite)
    assert int(state.counters.successful_update) == 0
    assert int(state.accumulation.microsteps_in_window) == 0
    check_equal(params, plan.trainable)
