import numpy as np
import pytest

from rhizome_starter.data import epoch
from rhizome_starter.evaluate import check_equal
from rhizome_starter.train import fit


def test_resume_preserves_next_update(tmp_path):
    path = tmp_path / "pause"
    first = fit(save_at=path, accumulation=2)
    assert int(first.state.accumulation.microsteps_in_window) == 1
    assert int(first.state.counters.successful_update) == 0
    resumed = fit(resume=path, accumulation=2)
    full = fit(accumulation=2)
    assert first.records + resumed.records == full.records
    np.testing.assert_allclose(
        full.losses, first.losses + resumed.losses, rtol=1e-5, atol=1e-6
    )
    check_equal((full.model, full.state), (resumed.model, resumed.state))


def test_replay_rejects_changed_records(tmp_path):
    x = np.zeros((16, 16, 16, 3), dtype=np.uint8)
    np.savez(tmp_path / "train.npz", images=x, labels=np.arange(16) % 4)
    state = epoch(local=tmp_path).state
    x[0, 0, 0, 0] = 1
    np.savez(tmp_path / "train.npz", images=x, labels=np.arange(16) % 4)
    from xylax.core.replay import ReplayError

    with pytest.raises(ReplayError):
        epoch(local=tmp_path, state=state)
