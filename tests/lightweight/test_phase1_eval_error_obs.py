"""Regression coverage for phase1_eval's FailAwareWrapper error return."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest


_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_PHASE1_EVAL = _PROJECT_ROOT / "challenge_interface/scripts/phase1_eval.py"


@pytest.mark.parametrize("error_obs", [None, {}])
def test_run_episode_keeps_error_status_without_indexing_missing_obs(monkeypatch, error_obs) -> None:
    # phase1_eval imports organizer-only dependencies that this lightweight test
    # does not need. Stub those imports and exercise its real run_episode function.
    stubs = {
        "imageio": types.ModuleType("imageio"),
        "cv2": types.ModuleType("cv2"),
        "robomme": types.ModuleType("robomme"),
        "robomme.env_record_wrapper": types.ModuleType("robomme.env_record_wrapper"),
        "challenge_interface.client": types.ModuleType("challenge_interface.client"),
        "challenge_interface.client_http": types.ModuleType("challenge_interface.client_http"),
    }
    stubs["robomme.env_record_wrapper"].BenchmarkEnvBuilder = object
    stubs["challenge_interface.client"].PolicyClient = object
    stubs["challenge_interface.client_http"].PolicyHTTPClient = object
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    spec = importlib.util.spec_from_file_location("phase1_eval_under_test", _PHASE1_EVAL)
    assert spec is not None and spec.loader is not None
    phase1_eval = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(phase1_eval)

    frame = np.zeros((2, 2, 3), dtype=np.uint8)

    class Client:
        def reset(self):
            return {"reset_finished": True}

        def infer(self, inputs):
            return {"actions": [np.zeros(8)]}

    class Env:
        def reset(self):
            return {
                "front_rgb_list": [frame],
                "wrist_rgb_list": [frame],
            }, {"task_goal": ["repro goal"]}

        def step(self, action):
            # Both wrappers omit task_goal from their terminal error info.
            return error_obs, 0.0, True, False, {
                "status": "error",
                "error_message": "sim failure",
                "exception_type": "RuntimeError",
            }

        def close(self):
            self.closed = True

    class Builder:
        def make_env_for_episode(self, **kwargs):
            return Env()

    outcome, video_frames, task_goal = phase1_eval.run_episode(
        Client(),
        Builder(),
        0,
        "Repro",
        use_depth=False,
        use_camera_params=False,
        action_space="joint_angle",
    )

    assert outcome == "error"
    assert len(video_frames) == 1
    assert task_goal == "repro goal"
