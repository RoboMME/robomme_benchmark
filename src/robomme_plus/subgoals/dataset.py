"""Read the published RoboMME-Plus subgoals (``subgoals/`` in the H5 or LeRobot training data)."""

import json
from pathlib import Path

TRACKS = ('planner', 'online')
FORMS = ('simple', 'grounded_front', 'grounded')  # plain, one view (front, regular RoboMME), front + wrist


def load_episode(root, task, task_episode):
    """Per-frame subgoals of one episode; item ``t`` is H5 ``timestep_t`` / LeRobot ``frame_index == t``."""
    path = Path(root)/'subgoals'/task/f'episode_{task_episode}.jsonl'
    with open(path) as stream:
        return [json.loads(line) for line in stream]


def subgoal(frame, track='planner', form='grounded'):
    """One subgoal string of a frame: ``track`` planner|online, ``form`` simple|grounded_front|grounded."""
    if track not in TRACKS or form not in FORMS:
        raise ValueError(f'track must be one of {TRACKS} and form one of {FORMS}')
    return frame[track][form]


def episodes(root):
    """``(task, task_episode)`` pairs that have published subgoals."""
    return sorted((path.parent.name, int(path.stem.split('_')[1]))
                  for path in (Path(root)/'subgoals').glob('*/episode_*.jsonl'))
