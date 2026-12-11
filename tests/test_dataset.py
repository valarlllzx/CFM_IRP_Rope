import h5py
import numpy as np

from envs.config import DATA_DIR


def test_trace_dataset_is_21d_actions_with_3d_goals():
    with h5py.File(DATA_DIR / "initial/dense_trace.h5") as file:
        assert file.attrs["schema"] == "trace_3d_v1"
        assert file.attrs["action_dim"] == 21
        assert file.attrs["goal_dim"] == 3
        for split in ("train", "val"):
            labels = file[f"{split}/A"]
            trace = file[f"trajectories/{split}/A"]
            assert labels["action"].shape[1] == 21
            assert labels["goal"].shape[1] == 3
            ids, frames = labels["trajectory_id"][:], labels["frame"][:]
            offsets = trace["offsets"][:]
            np.testing.assert_array_equal(trace["action"][:][ids], labels["action"][:])
            np.testing.assert_array_equal(
                trace["rope_nodes"][:, -1][offsets[ids] + frames], labels["goal"][:])
