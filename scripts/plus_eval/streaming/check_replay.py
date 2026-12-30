"""Check the streaming mode against serial mode on a real episode.

A test policy sends short random motions with random pauses. The logged actions are then
executed again in serial mode; every observation must be equal.

python scripts/plus_eval/streaming/check_replay.py --task StopCube --episode 5 --steps 200
"""

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from robomme_plus.streaming import StreamingSession  # noqa: E402
from robomme_plus.streaming.server import Episode, to_array  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--action-space", choices=("joint_angle", "ee_pose"), default="joint_angle")
    parser.add_argument("--max-pause", type=float, default=1.5, help="seconds between two sends")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or Path(tempfile.mkdtemp(prefix="plus-streaming-check-"))
    moving = 6 if args.action_space == "joint_angle" else 3
    state = "joint_state_list" if args.action_space == "joint_angle" else "eef_state_list"
    rng = np.random.default_rng(0)

    with StreamingSession(args.task, args.episode, output, action_space=args.action_space) as session:
        start = session.published
        time.sleep(1)
        assert session.published == start, "the scene moved before the first action"
        pose = np.array(session.latest()[state], dtype=float).reshape(-1)
        pose = np.append(pose[:7 if args.action_space == "joint_angle" else 6], 1.)
        while session.published < start + args.steps and not session.ended:
            chunk = np.repeat(pose[None], rng.integers(1, 12), axis=0)
            chunk[:, :moving] += np.cumsum(rng.normal(0, .004, (len(chunk), moving)), axis=0)
            session.send(chunk)
            time.sleep(rng.uniform(.02, args.max_pause))
        live = np.array(session.history(start))

    result = json.loads((output / "result.json").read_text())
    log = [json.loads(line) for line in (output / "steps.jsonl").read_text().splitlines()]
    episode = Episode(args.task, args.episode, args.action_space, "test")
    images = [k for k in live.dtype.names if "rgb" in k or "depth" in k]
    states = [k for k in live.dtype.names if k.endswith("_list") and k not in images]
    equal = checked = 0
    difference = 0.
    for row in log:
        frames = live[live["step"] == row["step"]]
        obs, *_ = episode.step(row["action"])
        for i, frame in enumerate(frames):
            checked += 1
            equal += all(np.array_equal(to_array(obs[k][i]), frame[k]) for k in images)
            difference = max(difference, *(float(np.abs(to_array(obs[k][i]) - frame[k]).max())
                                           for k in states))
    episode.env.close()
    gaps = np.diff([row["at_ms"] for row in log]) - [row["sim_ms"] for row in log[:-1]]
    repeated = np.array([row["source"] == -1 for row in log[1:]])
    print(json.dumps(dict(
        task=args.task, episode=args.episode, action_space=args.action_space,
        steps=result["steps"], repeated_steps=result["repeated_steps"], trials=log[-1]["trial"] + 1,
        action_errors=sum(row["action_error"] for row in log),
        equal_frames=f"{equal}/{checked}", largest_state_difference=difference,
        wait_ms_queued=round(float(np.median(gaps[~repeated])), 1) if (~repeated).any() else None,
        wait_ms_repeated=round(float(np.median(gaps[repeated])), 1) if repeated.any() else None,
        sim_ms_median=result["sim_ms_median"], sim_ms_max=result["sim_ms_max"])))
    raise SystemExit(0 if equal == checked and checked else 1)


if __name__ == "__main__":
    main()
