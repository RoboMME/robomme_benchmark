"""Policy side of the streaming mode. Needs only numpy, not the simulator."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np

from .protocol import (
    ENDED, FIRST_ACTION_S, FRAME_INFO, HEADER, REPEATED, WAIT_MS, open_shared,
)


class StreamingSession:
    """One episode in its own simulator process.

    history() and latest() never wait. send() returns at once and never pauses the simulator.
    Frames are records: frame["front_rgb_list"], ..., plus "step", "source" and "trial".
    """

    def __init__(self, task, episode, output, *, action_space="joint_angle", dataset="test",
                 wait_ms=WAIT_MS, first_action_s=FIRST_ACTION_S, sim_python=None, start_timeout=600):
        self.result, self._sent, self._replies = None, 0, {}
        self._connection = self._process = None
        output = Path(output).resolve()
        output.mkdir(parents=True, exist_ok=True)
        shared = "/dev/shm" if os.path.isdir("/dev/shm") else None
        self._folder = tempfile.mkdtemp(prefix="robomme-plus-", dir=shared)
        socket = os.path.join(self._folder, "s")
        python = sim_python or os.environ.get("ROBOMME_SIM_PYTHON") or sys.executable
        env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[2]))
        self._log = open(output / "simulator.log", "w")
        try:
            self._process = subprocess.Popen(
                [python, "-m", "robomme_plus.streaming.server", socket, "--task", task,
                 "--episode", str(episode), "--dataset", dataset, "--action-space", action_space,
                 "--wait-ms", str(wait_ms), "--first-action-s", str(first_action_s),
                 "--output", str(output)],
                env=env, stdin=subprocess.DEVNULL, stdout=self._log, stderr=self._log)
            self._connection = self._connect(socket, start_timeout, output)
            hello = json.loads(self._connection.recv_bytes())
        except BaseException:
            self.close()
            raise
        self.info, self.max_steps = hello["info"], hello["max_steps"]
        self.intrinsics = {k: np.array(v) for k, v in hello["intrinsics"].items()}
        goal = self.info["task_goal"]
        self.goal = goal if isinstance(goal, str) else goal[0]
        self._header, self._frames = open_shared(socket, hello["fields"], hello["capacity"], "r")

    def _connect(self, socket, timeout, output):
        deadline = time.monotonic() + timeout
        while True:
            try:
                return Client(socket, "AF_UNIX")
            except (FileNotFoundError, ConnectionRefusedError):
                if self._process.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError(
                        f"The simulator did not start; see {output / 'simulator.log'}") from None
                time.sleep(.05)

    def _read(self, name):
        return int(self._header[HEADER.index(name)])

    @property
    def ended(self):
        return self._read("phase") == ENDED

    @property
    def published(self):
        """Number of frames so far, including the demonstration."""
        return self._read("published")

    @property
    def demo(self):
        """Demonstration frames, without the current frame."""
        return self._frames[:self._read("demo_frames")]

    def latest(self):
        return self._frames[self.published - 1]

    def history(self, start=0, stop=None):
        return self._frames[start:self.published if stop is None else stop]

    def send(self, actions, *, start_step=None, replace=True, reply=False):
        """Queue one action or a chunk, and return the message number.

        Row i runs at simulator step start_step + i; by default as soon as possible.
        replace=False adds the rows after those already queued.
        """
        rows = np.atleast_2d(np.asarray(actions, dtype=np.float64))
        if rows.ndim != 2 or not rows.size:
            raise ValueError(f"Expected one action or a chunk of actions, got {rows.shape}")
        self._drain()
        self._sent += 1
        try:
            self._connection.send_bytes(json.dumps(dict(
                op="actions", actions=rows.tolist(), start=start_step, replace=replace,
                trial=self._read("trial"), reply=reply)).encode())
        except OSError:  # The episode ended in the meantime.
            self._drain()
        return self._sent - 1

    def _receive(self):
        message = json.loads(self._connection.recv_bytes())
        if "result" in message:
            self.result = message["result"]
        else:
            self._replies[message["done"]] = message

    def _drain(self):
        try:
            while self._connection.poll():
                self._receive()
        except (EOFError, OSError):
            pass

    def wait_until_run(self, message):
        """Wait for an action sent with reply=True. None if the episode ended before it ran."""
        while message not in self._replies and self.result is None:
            try:
                self._receive()
            except (EOFError, OSError):
                raise RuntimeError("The simulator process stopped; see simulator.log") from None
        return self._replies.pop(message, None)

    def finish(self):
        """Wait for the end of the episode and return its result."""
        while self.result is None:
            try:
                self._receive()
            except (EOFError, OSError):
                raise RuntimeError("The simulator process stopped; see simulator.log") from None
        return self.result

    def close(self):
        """Stop the simulator. An unfinished episode counts as an error."""
        if self._connection is not None:
            try:
                self._connection.send_bytes(b'{"op": "close"}')
                deadline = time.monotonic() + 20
                while self.result is None and self._connection.poll(
                        max(0, deadline - time.monotonic())):
                    self._receive()
            except (EOFError, OSError):
                pass
            self._connection.close()
            self._connection = None
        if self._process is not None:
            try:
                self._process.wait(30 if self.result else 1)
            except subprocess.TimeoutExpired:
                self._process.kill()
                self._process.wait()
            self._process = None
        self._log.close()
        shutil.rmtree(self._folder, ignore_errors=True)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class StreamingEnv:
    """The usual reset() and step(), so an existing policy runs in streaming mode unchanged.

    The scene goes on while the policy computes. step() therefore returns every frame since the
    previous call; info["repeated"] marks those of repeated actions. Takes the arguments of
    StreamingSession.
    """

    def __init__(self, *args, **kwargs):
        self._args, self._kwargs, self.session = args, kwargs, None

    def _observation(self, frames):
        return {k: [np.array(x) for x in frames[k]]
                for k in frames.dtype.names if k not in FRAME_INFO}

    def reset(self):
        if self.session is not None:
            raise RuntimeError("Create a new StreamingEnv for each episode")
        self.session = StreamingSession(*self._args, **self._kwargs)
        self._seen = self.session.published
        return (self._observation(self.session.history()),
                {**self.session.info, **self.session.intrinsics})

    def step(self, action):
        session = self.session
        reply = session.wait_until_run(session.send(action, reply=True))
        info = dict(reply["info"] if reply else session.result["info"])
        frames = session.history(self._seen, reply["frames"] if reply else None)
        self._seen += len(frames)
        info["repeated"] = (frames["source"] == REPEATED).tolist()
        status = info.get("status")
        ended = status in ("success", "fail", "timeout", "error")
        if ended:
            session.finish()
        return (self._observation(frames), float(status == "success"),
                ended and status != "timeout", status == "timeout", info)

    def close(self):
        if self.session is not None:
            self.session.close()
