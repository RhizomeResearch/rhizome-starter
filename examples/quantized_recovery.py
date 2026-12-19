"""Screen candidates under a byte budget before touching the final split."""

import equinox as eqx
import jax
import lignax
import meristax.finetune as mxft
import meristax.quantize as mxq
from lignax import ptq

from rhizome_starter.evaluate import accuracy, batches, check_equal, logits, run
from rhizome_starter.models import Classifier, patches
from rhizome_starter.quantize import adapter, prepare, reload_model
from rhizome_starter.train import fit


def experiment(path):
    base = fit().model
    inputs = jax.vmap(patches)(batches("calibration")["image"])
    factor = ptq.factor_hessian(
        ptq.InputStats.observe(inputs), percdamp=0.01, actorder=True
    )
    assert bool(factor.status.converged)
    fitted = ptq.gptq(base.features.weight, factor, lignax.presets.w4_per_channel)
    gptq = eqx.tree_at(lambda m: m.features.weight, base, fitted)
    prepared = prepare(base)
    int4 = lignax.convert(prepared)
    fixed = fit(mxq.prepare_fixed_codes(int4), spec=mxft.quant_scales_trainable_spec())
    recovered = mxq.freeze_codes(fixed.model)
    check_equal(recovered.features.weight.values, int4.features.weight.values)
    candidates = {
        "float": base,
        "int8": lignax.convert(prepare(base, lignax.presets.w8_per_channel)),
        "int4": int4,
        "gptq": gptq,
        "scales": recovered,
        "qat": lignax.convert(fit(prepared, qat=True).model),
    }
    screen = batches("screen")
    scores = {}
    for name, model in candidates.items():
        restored, size = reload_model(path / name, model, Classifier())
        check_equal(logits(model, screen), logits(restored, screen))
        candidates[name] = restored
        scores[name] = {"bytes": size, "accuracy": accuracy(restored, screen)}
    tuned = adapter(candidates["int4"], path / "adapter", screen)
    candidates["adapter"] = tuned.model
    scores["adapter"] = {
        "bytes": scores["int4"]["bytes"]
        + sum(f.stat().st_size for f in (path / "adapter").rglob("*") if f.is_file()),
        "accuracy": accuracy(tuned.model, screen),
    }
    budget = 8192
    eligible = [
        name
        for name, s in scores.items()
        if s["bytes"] <= budget and s["accuracy"] >= scores["float"]["accuracy"] - 0.05
    ]
    selected = min(eligible, key=lambda n: scores[n]["bytes"], default=None)
    return {
        "screen": scores,
        "budget": budget,
        "calibration_rows": len(inputs),
        "selected": selected,
        "final_accuracy": accuracy(candidates[selected], batches("final"))
        if selected
        else None,
    }


if __name__ == "__main__":
    run(experiment)
