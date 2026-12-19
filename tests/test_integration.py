import json
import runpy
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize(
    "script",
    sorted((Path(__file__).parents[1] / "examples").rglob("*.py")),
    ids=lambda p: p.stem,
)
def test_example(script, monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script)])
    runpy.run_path(str(script), run_name="__main__")
    (report,) = Path("outputs").glob("*/metrics.json")
    metrics = json.loads(report.read_text())
    assert metrics
    if script.stem == "train_and_resume":
        assert metrics["updates"] == 4 and metrics["float_accuracy"] > 0.25
        assert metrics["trainable"] == (48 + 1) * 16 + (16 + 1) * 4
    if script.stem == "parameter_efficient":
        # A rank-two factor pair contributes 2 * (input + output) per projection.
        head = (16 + 1) * 4
        expected = {"head": head, "partial": head + 16, "lora": 2 * (48 + 16 + 16 + 4)}
        assert {k: v["trainable"] for k, v in metrics.items()} == expected
        assert all(v["updates"] == 4 for v in metrics.values())
    if script.stem == "quantized_recovery":
        assert (
            metrics["selected"]
            and metrics["screen"][metrics["selected"]]["bytes"] <= metrics["budget"]
        )
    if script.stem == "multimodal_retrieval":
        assert (
            metrics["baseline"]["image@1"] > 0.25
            and metrics["baseline"]["text@1"] > 0.25
        )
