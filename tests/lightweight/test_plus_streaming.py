"""Clock, queue and information rules of the streaming mode, without a simulator."""

import json
from multiprocessing import Pipe
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from robomme_plus.streaming import protocol
from robomme_plus.streaming.server import ActionQueue, FrameStore, public_info, run_episode

pytestmark = pytest.mark.lightweight


class Env:
    """Counts steps; can be slow, reject actions or restart a trial at chosen steps."""

    def __init__(self, steps, slow=None, rejects=(), resets=()):
        self.steps, self.slow, self.rejects, self.resets = steps, slow or {}, rejects, resets
        self.actions = []

    def hold(self):
        return [9.]

    def step(self, action):
        index = len(self.actions)
        self.actions.append(action[0])
        time.sleep(self.slow.get(index, 0))
        ended = len(self.actions) == self.steps
        info = dict(status="success" if ended else "ongoing")
        if action[0] in self.rejects:
            info["action_error"] = True
        if index in self.resets:
            info["trial_reset"] = True
        return {}, ended, info


class Publish:
    count = 0

    def __init__(self):
        self.headers = []

    def header(self, **values):
        self.headers.append(values)

    def frames(self, *args, **kwargs):
        pass


def actions(*values, trial=0, replace=True, start=None, reply=False):
    return dict(op="actions", actions=[[v] for v in values], trial=trial, replace=replace,
                start=start, reply=reply)


def play(env, script, wait=.02, first=5, publish=None):
    """script: [(pause in seconds, message), ...]"""
    policy, simulator = Pipe()
    result = []
    thread = threading.Thread(target=lambda: result.extend(run_episode(
        env, simulator, publish or Publish(), wait_s=wait, first_action_s=first)))
    thread.start()
    for pause, message in script:
        time.sleep(pause)
        policy.send_bytes(json.dumps(message).encode())
    thread.join(20)
    assert result, "the episode did not end"
    return result[0], result[1], policy


def gaps(log):
    return np.diff([row["at_ms"] for row in log])


def test_an_empty_queue_repeats_the_last_action_and_steps_count():
    env = Env(10)
    result, _, _ = play(env, [(0, actions(1, 2, 3))])
    assert env.actions == [1, 2] + [3]*8
    assert (result["repeated_steps"], result["steps"], result["success"]) == (7, 10, True)


def test_queued_actions_run_at_once_and_only_an_empty_queue_waits():
    _, log, _ = play(Env(20), [(0, actions(*range(10)))], wait=.05)
    assert np.median(gaps(log)[:9]) < 5
    assert 49 < np.median(gaps(log)[9:]) < 60


def test_an_action_that_arrives_during_the_wait_runs_at_once():
    _, log, _ = play(Env(3), [(0, actions(1)), (.05, actions(2))], wait=.5)
    assert log[1]["source"] == 1 and log[1]["at_ms"] < 250


def test_the_first_action_is_not_timed_but_has_a_cap():
    result, log, _ = play(Env(3), [(.3, actions(1))])
    assert result["success"] and len(log) == 3
    result, log, _ = play(Env(3), [], first=.1)
    assert (result["end"], result["status"], log) == ("no first action", "error", [])


def test_a_slow_simulator_causes_no_repeats_for_a_fast_policy():
    policy, simulator = Pipe()
    env = Env(12, slow={i: .06 for i in range(12)})

    class Answer(Publish):
        def frames(self, *args, **kwargs):  # Answers 5 ms after every observation.
            value = len(env.actions)
            if value < 12:
                threading.Timer(.005, lambda: policy.send_bytes(
                    json.dumps(actions(value)).encode())).start()

    policy.send_bytes(json.dumps(actions(0)).encode())
    result, _ = run_episode(env, simulator, Answer(), wait_s=.05, first_action_s=5)
    assert result["repeated_steps"] == 0 and env.actions == list(range(12))


def test_new_actions_replace_or_extend_the_queue():
    env = Env(6)
    play(env, [(0, actions(1, 2)), (0, actions(3, 4, replace=False))])
    assert env.actions == [1, 2, 3, 4, 4, 4]
    env = Env(20, slow={i: .02 for i in range(20)})
    play(env, [(0, actions(*[1]*20)), (.1, actions(2))])
    switch = env.actions.index(2)
    assert 1 < switch < 19 and set(env.actions[switch:]) == {2}


def test_rows_whose_step_has_passed_are_dropped():
    queue = ActionQueue()
    queue.add(0, [[1], [2], [3]], now=12, start=10)
    assert queue.expired == 2 and queue.pop(12) == (0, [3]) and not len(queue)


def test_a_rejected_action_is_not_repeated():
    env = Env(5, rejects=(7,))
    play(env, [(0, actions(1, 7))])
    assert env.actions == [1, 7, 1, 1, 1]
    env = Env(3, rejects=(7,))
    play(env, [(0, actions(7))])
    assert env.actions == [7, 9, 9]  # Nothing accepted yet: hold still.


def test_a_new_trial_waits_again_and_ignores_actions_from_the_old_one():
    env = Env(6, resets=(1,))
    result, log, policy = play(env, [
        (0, actions(1, 2, 3, 4)), (.15, actions(5, trial=0, reply=True)), (.05, actions(6, trial=1))])
    assert env.actions == [1, 2, 6, 6, 6, 6]
    assert [row["trial"] for row in log] == [0, 0, 1, 1, 1, 1]
    assert json.loads(policy.recv_bytes())["dropped"]


def test_the_end_is_published_before_the_last_action_is_reported():
    publish = Publish()
    _, _, policy = play(Env(2), [(0, actions(1, 2, reply=True))], publish=publish)
    first_end = next(i for i, h in enumerate(publish.headers) if h.get("phase") == protocol.ENDED)
    assert first_end == len(publish.headers) - 2  # Set with the last step, then once more at exit.
    assert json.loads(policy.recv_bytes())["info"]["status"] == "ongoing"


def test_oracle_information_stays_in_the_simulator():
    info = dict(status="ongoing", task_goal=["press"], max_steps=np.array([300]),
                simple_subgoal_online="secret", grounded_subgoal_online="secret",
                oracle_policy_step=100, success=False)
    assert public_info(info) == dict(status="ongoing", task_goal=["press"], max_steps=300)


def test_frames_keep_the_observation_types_and_marks(tmp_path):
    obs = {"front_rgb_list": [np.full((4, 4, 3), i, np.uint8) for i in range(3)],
           "front_depth_list": [np.full((4, 4, 1), i, np.int16) for i in range(3)],
           "joint_state_list": [np.full(7, i, np.float32) for i in range(3)]}
    store = FrameStore(str(tmp_path / "s"), obs, 10)
    store.frames(obs)
    store.frames({k: v[:1] for k, v in obs.items()}, step=0, source=protocol.REPEATED, trial=1)
    store.frames({}, step=1)  # A step without a frame.
    header, frames = protocol.open_shared(str(tmp_path / "s"), store.fields, 10, "r")
    assert header[protocol.HEADER.index("published")] == 4
    assert frames["front_depth_list"].dtype == np.int16
    np.testing.assert_array_equal(frames["joint_state_list"][:, 0][:4], [0, 1, 2, 0])
    assert frames["source"][:4].tolist() == [-2, -2, -2, -1]


def test_the_client_does_not_load_the_simulator():
    source = Path(protocol.__file__).resolve().parents[2]
    code = ("import sys; sys.path.insert(0, sys.argv[1]); import robomme_plus.streaming; "
            "print([m for m in ('torch', 'sapien', 'mani_skill', 'gymnasium') if m in sys.modules])")
    result = subprocess.run([sys.executable, "-c", code, str(source)], capture_output=True, text=True)
    assert result.stdout.strip() == "[]", result.stderr
