import lignax
import meristax.quantize as mxq
from meristax.serialization import load_weights, save_model


def reload_model(path, model, template):
    save_model(path, model, {"architecture": type(template).__name__})
    size = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return load_weights(template, path=path), size


def prepare(model, spec=lignax.presets.w4_per_channel):
    return lignax.prepare(model, mxq.weight_plan(model, spec, min_in_features=16))


def adapter(base, path, batch):
    import jax
    import meristax.training as mxt

    from .evaluate import check_equal, logits
    from .train import fit

    config = mxt.LoRAConfig(
        target=mxt.TargetSpec(predicate=mxt.is_linear), rank=2, alpha=4.0
    )
    model = mxt.apply_lora(base, config, key=jax.random.key(12))
    spec = mxt.TrainableSpec(mode="peft", method_name="lora", train_head=False)
    result = fit(model, spec=spec)
    mxt.save_delta(result.model, path, base_model=base, spec=spec)
    loaded = mxt.load_delta(base, path)
    check_equal(logits(loaded, batch), logits(result.model, batch))
    result.model = loaded
    return result
