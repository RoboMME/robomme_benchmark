"""Run published Code-as-Memory (CaM) solutions, unchanged, in serial or streaming mode.

CaM's own episode runner executes the policy; only the environment object differs. Needs a
CaM checkout (github.com/YinpeiDai/Code-as-Memory) and its simulator environment:

PYTHONPATH=$CAM/src $CAM/envs/robomme_plus/.venv/bin/python \
  scripts/plus_eval/streaming/run_code_as_memory.py --cam-root $CAM --mode streaming \
  --task StopCube --episode 10 --output runs/cam-streaming
python scripts/plus_eval/streaming/compare_modes.py runs/cam-streaming
"""

import argparse
import json
from pathlib import Path
import sys
import time

SOURCE = Path(__file__).resolve().parents[3] / "src"
sys.path.insert(0, str(SOURCE))
from cam.harness.broker import execute  # noqa: E402
from cam.harness.prepare import make_runtime  # noqa: E402
from cam.harness.solutions import load_solutions  # noqa: E402
from cam.interface.robomme_plus.adapter import RoboMMEPlus  # noqa: E402
from robomme_plus.streaming import StreamingEnv, WAIT_MS  # noqa: E402


class TimedEnv:
    """Logs the policy's time before each step and the frames it got back."""

    def __init__(self, env, path):
        self.env, self.log, self.returned = env, open(path, "w"), None

    def reset(self):
        result = self.env.reset()
        self.returned = time.perf_counter()
        return result

    def step(self, action):
        called = time.perf_counter()
        result = self.env.step(action)
        info = result[-1]
        self.log.write(json.dumps(dict(
            think_ms=round(1e3 * (called - self.returned), 2), action=[float(x) for x in action],
            repeated=sum(info.get("repeated", [])), action_error=bool(info.get("action_error")))) + "\n")
        self.returned = time.perf_counter()
        return result

    def close(self):
        self.log.close()
        self.env.close()

    def __getattr__(self, name):
        return getattr(self.env, name)


class Adapter(RoboMMEPlus):
    def __init__(self, args, output):
        super().__init__(SOURCE / "robomme_plus")
        self.args, self.output = args, output

    def make_environment(self, metadata, task, episode, split, depth, **options):
        if self.args.mode == "streaming":
            env = StreamingEnv(task, episode, self.output / "streaming", action_space="ee_pose",
                               wait_ms=self.args.wait_ms)
        else:
            env = super().make_environment(metadata, task, episode, split, depth, **options)
        return TimedEnv(env, self.output / "policy_steps.jsonl")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cam-root", type=Path, required=True)
    parser.add_argument("--solutions", default="solutions/robomme_plus/v2/demo_interaction_R10")
    parser.add_argument("--mode", choices=("serial", "streaming"), required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--wait-ms", type=float, default=WAIT_MS)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve() / args.mode / f"{args.task}-{args.episode:02d}"
    output.mkdir(parents=True)

    # Checks every program file against its published hash.
    spec, _, published = load_solutions(args.cam_root / args.solutions, tasks=[args.task])
    for name, data in published["files"][args.task].items():
        path = output / "program" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    venv = args.cam_root.resolve() / ".venv"
    policy_python = dict(base=str((venv / "bin/python").resolve().parent.parent), prefix=str(venv),
                         packages=str(venv / "lib/python3.11/site-packages"))
    adapter = Adapter(args, output)
    # Full recording traces the policy's system calls, which would slow it down.
    config = {**spec["evaluation_config"], "evaluation_recording": "results"}
    result = execute(adapter, adapter.source / "env_metadata/test", args.task, args.episode, "test",
                     output / "program", make_runtime(output / "runtime"), output / "episode",
                     config, policy_python=policy_python)
    print(json.dumps({k: result[k] for k in ("task", "episode", "status", "steps", "seconds", "error")}))


if __name__ == "__main__":
    main()
