"""Offline coverage for episode-level failure handling in dataset replay."""

import runpy
import sys
from pathlib import Path
from types import ModuleType

import h5py
import imageio.v2 as imageio
import numpy as np
import pytest


@pytest.mark.lightweight
def test_dataset_replay_continues_after_reset_error(tmp_path, monkeypatch, capsys):
    script = Path(__file__).resolve().parents[2] / "scripts" / "dataset_replay.py"
    closed = []
    stepped = []
    frames = {"front_rgb_list": [np.zeros((16, 16, 3), dtype=np.uint8)],
              "wrist_rgb_list": [np.zeros((16, 16, 3), dtype=np.uint8)]}

    class ReplayEnv:
        def __init__(self, index):
            self.index = index

        def reset(self):
            if self.index == 0:
                raise RuntimeError("synthetic reset failure")
            return frames, {}

        def step(self, action):
            stepped.append(self.index)
            np.testing.assert_array_equal(action, np.full(8, self.index))
            if self.index == 1:
                return None, 0.0, True, False, {
                    "status": "error",
                    "error_message": "synthetic step failure",
                }
            return frames, 0.0, True, False, {"status": "success"}

        def close(self):
            closed.append(self.index)

    class Builder:
        def __init__(self, *, env_id, dataset, action_space, gui_render):
            assert (env_id, dataset, action_space, gui_render) == (
                "BinFill", "train", "joint_angle", False
            )

        @staticmethod
        def get_task_list():
            return ["BinFill"]

        @staticmethod
        def make_env_for_episode(index):
            return ReplayEnv(index)

    wrapper = ModuleType("robomme.env_record_wrapper")
    wrapper.BenchmarkEnvBuilder = Builder
    monkeypatch.setitem(sys.modules, wrapper.__name__, wrapper)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [str(script), "--h5-data-dir", str(tmp_path)])
    with h5py.File(tmp_path / "record_dataset_BinFill.h5", "w") as dataset:
        for index in range(3):
            episode = dataset.create_group(f"episode_{index}")
            episode["setup/task_goal"] = [b"test"]
            episode["timestep_0/action/joint_action"] = np.full(8, index)

    runpy.run_path(str(script), run_name="__main__")

    assert closed == [0, 1, 2]
    assert stepped == [1, 2]
    output = capsys.readouterr().out
    assert "synthetic reset failure" in output
    assert "synthetic step failure" in output
    video_dir = tmp_path / "runs" / "replay_videos" / "joint_angle"
    assert sorted(path.name for path in video_dir.iterdir()) == [
        "error_BinFill_ep1_test.mp4",
        "success_BinFill_ep2_test.mp4",
    ]
    with imageio.get_reader(video_dir / "success_BinFill_ep2_test.mp4") as reader:
        assert reader.count_frames() == 2
