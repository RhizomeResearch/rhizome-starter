"""Change one factor per arm and keep the initialization and record order fixed."""

from rhizome_starter.evaluate import accuracy, batches, run
from rhizome_starter.train import fit


def experiment(path):
    report = {}
    batch = batches("screen")
    for name in ("adamw", "muon", "compressed_adamw"):
        result = fit(
            optimizer="muon" if name == "muon" else "adamw",
            compressed=name == "compressed_adamw",
        )
        updates = int(result.state.counters.successful_update)
        assert updates == len(result.losses)
        if name == "adamw":
            order = result.records
        else:
            assert result.records == order
        report[name] = {
            "updates": updates,
            "state_bytes": result.state_bytes,
            "loss": result.losses,
            "accuracy": accuracy(result.model, batch),
        }
    assert report["compressed_adamw"]["state_bytes"] < report["adamw"]["state_bytes"]
    return report


if __name__ == "__main__":
    run(experiment)
