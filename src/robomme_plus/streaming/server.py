"""Simulator process of the streaming mode. It owns the clock; the policy cannot pause it.

Started by the client: python -m robomme_plus.streaming.server SOCKET --task T --episode N ...
"""

import argparse
import gc
import json
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np

from .protocol import (
    ENDED, FIRST_ACTION_S, HEADER, NO_ACTION, PUBLIC_INFO, REPEATED, RUNNING, WAIT_MS, WAITING,
    open_shared,
)


def to_array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def public_info(info):
    """The allowed fields as plain JSON values."""
    result = {}
    for key in PUBLIC_INFO:
        value = info.get(key)
        if value is not None and not isinstance(value, (str, int, float, bool)):
            value = to_array(value).reshape(-1).tolist()
            value = value[0] if len(value) == 1 and key != "task_goal" else value
        if value is not None:
            result[key] = value
    return result


class ActionQueue:
    """Future actions by simulator step."""

    def __init__(self):
        self.actions, self.expired = {}, 0

    def __contains__(self, step):
        return step in self.actions

    def __len__(self):
        return len(self.actions)

    def add(self, message, actions, now, start=None, replace=True):
        """Row i runs at step start + i. Rows whose step has passed are dropped."""
        if start is None:
            start = now if replace or not self.actions else max(self.actions) + 1
        if replace:
            self.actions = {k: v for k, v in self.actions.items() if k < start}
        for step, row in enumerate(actions, start):
            if step < now:
                self.expired += 1
            else:
                self.actions[step] = (message, row)

    def pop(self, step):
        return self.actions.pop(step)

    def clear(self):
        self.actions.clear()


def run_episode(env, connection, publish, *, wait_s, first_action_s, clock=time.perf_counter):
    """Run one episode and return (result, one log row per simulator step).

    env.step(action) -> (obs, ended, info); env.hold() -> an action that keeps still.
    """
    queue, log = ActionQueue(), []
    messages = step = trial = repeated = 0
    waiting, last, end, info = True, None, None, {}
    wants_reply = set()

    def reply(message, **values):
        if message in wants_reply:
            wants_reply.discard(message)
            try:
                connection.send_bytes(json.dumps(
                    dict(done=message, frames=publish.count, **values)).encode())
            except OSError:
                pass  # The policy process is gone; the next receive ends the episode.

    def receive():
        nonlocal messages, end
        try:
            request = json.loads(connection.recv_bytes())
        except (EOFError, OSError):
            end = "policy closed"
            return
        if request["op"] == "close":
            end = "policy closed"
            return
        message, messages = messages, messages + 1
        if request.get("reply"):
            wants_reply.add(message)
        if request["trial"] != trial:  # Sent before the policy saw that the scene was reset.
            reply(message, info=public_info(info), dropped=True)
            return
        queue.add(message, request["actions"], step, request.get("start"), request["replace"])
        publish.header(queued=len(queue))

    def wait_for_action(seconds):
        """Return at once if an action is queued for this step, else wait for one."""
        while end is None and connection.poll(0):
            receive()
        deadline = clock() + seconds
        while end is None and step not in queue:
            remaining = deadline - clock()
            if remaining <= 0:
                return
            if connection.poll(remaining):
                receive()

    gc.collect()
    gc.freeze()
    gc.disable()  # No collection pauses during the episode.
    started = None
    try:
        while end is None:
            wait_for_action(first_action_s if waiting else wait_s)
            if end is not None:
                break
            if waiting and step not in queue:
                end = "no first action"
                break
            if waiting:
                waiting = False
                publish.header(phase=RUNNING)
            if step in queue:
                source, action = queue.pop(step)
            else:
                source, action = REPEATED, env.hold() if last is None else last
                repeated += 1
            began = clock()
            started = began if started is None else started
            obs, ended, info = env.step(action)
            elapsed = clock() - began
            # Repeating an unreachable pose would cost the error penalty every time.
            if not info.get("action_error"):
                last = action
            log.append(dict(step=step, trial=trial, source=source, action=list(action),
                            at_ms=round(1e3 * (began - started), 2), sim_ms=round(1e3 * elapsed, 2),
                            action_error=bool(info.get("action_error"))))
            if info.get("trial_reset"):  # A new trial starts like an episode: untimed first action.
                queue.clear()
                trial, waiting, last = trial + 1, True, None
            publish.frames(obs, step=step, source=source, trial=trial)
            step += 1
            phase = ENDED if ended else WAITING if waiting else RUNNING
            publish.header(trial=trial, queued=len(queue), phase=phase)
            if source >= 0:
                reply(source, info=public_info(info))
            if ended:
                end = "finished"
    finally:
        gc.enable()
        gc.unfreeze()
    publish.header(phase=ENDED)
    status = info.get("status") if end == "finished" else "error"
    times = [row["sim_ms"] for row in log]
    return dict(
        status=status, success=status == "success", end=end, steps=step, repeated_steps=repeated,
        messages=messages, expired_actions=queue.expired, wait_ms=1e3 * wait_s,
        sim_ms_median=float(np.median(times)) if times else None,
        sim_ms_max=max(times, default=None), info=public_info(info),
    ), log


class FrameStore:
    """Every frame of the episode, so a slow policy never loses one or blocks the simulator."""

    def __init__(self, path, obs, capacity):
        self.keys = [k for k, v in obs.items() if isinstance(v, list) and len(v)]
        self.fields = [[k, to_array(obs[k][-1]).dtype.str, list(to_array(obs[k][-1]).shape)]
                       for k in self.keys]
        self.capacity, self.count = capacity, 0
        self._header, self._frames = open_shared(path, self.fields, capacity, "w+")

    def header(self, **values):
        for key, value in values.items():
            self._header[HEADER.index(key)] = value

    def frames(self, obs, *, step=-1, source=NO_ACTION, trial=0):
        for i in range(len(obs[self.keys[0]]) if obs else 0):
            row = self._frames[self.count]
            for key in self.keys:
                row[key] = to_array(obs[key][i])
            row["step"], row["source"], row["trial"] = step, source, trial
            self.count += 1
        self.header(published=self.count)  # Last: readers only use published frames.


class Episode:
    """One test episode behind the small interface of run_episode."""

    def __init__(self, task, episode, action_space, dataset):
        from robomme_plus import BenchmarkEnvBuilder

        builder = BenchmarkEnvBuilder(task, dataset=dataset, action_space=action_space)
        self.max_steps = builder.episode_max_steps(episode)
        self.env = builder.make_env_for_episode(episode, **{
            f"include_{camera}_{kind}": True for camera in ("front", "wrist")
            for kind in ("depth", "camera_intrinsic", "camera_extrinsic")})
        self.obs, self.info = self.env.reset()
        if self.info.get("status") == "error" or not self.obs:
            raise RuntimeError(f"Episode setup failed: {self.info.get('error_message')}")
        self.pose = "joint_state_list" if action_space == "joint_angle" else "eef_state_list"
        self.intrinsics = {k: to_array(self.info[k]).tolist()
                           for k in ("front_camera_intrinsic", "wrist_camera_intrinsic")}

    def hold(self):
        size = 7 if self.pose == "joint_state_list" else 6
        return [*to_array(self.obs[self.pose][-1]).reshape(-1)[:size].astype(float).tolist(), 1.0]

    def step(self, action):
        obs, _, terminated, truncated, info = self.env.step(np.asarray(action, dtype=np.float64))
        self.obs = obs or self.obs
        ended = any(bool(to_array(x).reshape(-1)[-1]) for x in (terminated, truncated))
        return obs, ended or info.get("status") == "error", info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("socket")
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--dataset", choices=("train", "test"), default="test")
    parser.add_argument("--action-space", choices=("joint_angle", "ee_pose"), default="joint_angle")
    parser.add_argument("--wait-ms", type=float, default=WAIT_MS)
    parser.add_argument("--first-action-s", type=float, default=FIRST_ACTION_S)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    episode = Episode(args.task, args.episode, args.action_space, args.dataset)
    demo = len(episode.obs["front_rgb_list"]) - 1
    # MoveCube may restart its step limit once. The file is sparse: unused frames cost nothing.
    store = FrameStore(args.socket, episode.obs, demo + 2 * episode.max_steps + 256)
    store.header(demo_frames=demo, phase=WAITING)
    store.frames(episode.obs)
    with Listener(args.socket, "AF_UNIX") as listener, listener.accept() as connection:
        connection.send_bytes(json.dumps(dict(
            fields=store.fields, capacity=store.capacity, intrinsics=episode.intrinsics,
            info=public_info(episode.info), max_steps=episode.max_steps)).encode())
        result, log = run_episode(episode, connection, store, wait_s=args.wait_ms / 1e3,
                                  first_action_s=args.first_action_s)
        result.update(task=args.task, episode=args.episode, action_space=args.action_space)
        args.output.mkdir(parents=True, exist_ok=True)
        (args.output / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        (args.output / "steps.jsonl").write_text("".join(json.dumps(row) + "\n" for row in log))
        try:
            connection.send_bytes(json.dumps(dict(result=result)).encode())
        except OSError:
            pass
    episode.env.close()


if __name__ == "__main__":
    main()
