"""robomme_plus.subgoals.dataset reads the published per-frame subgoals."""
import json

import pytest

from robomme_plus.subgoals import load_episode, subgoal
from robomme_plus.subgoals.dataset import episodes


def test_load_published_episode_and_pick_track_and_form(tmp_path):
    label = {'simple': 'pick up the cube', 'grounded_front': 'pick up the cube at <5, 6>',
             'grounded': 'pick up the cube at <front: [5, 6]; wrist: [7, 8]>',
             'targets': [{'front': [5, 6], 'wrist': [7, 8]}], 'interval': [0, 1]}
    frames = [dict(frame_index=t, episode_index=3, is_video_demo=False, planner=label,
                   online=dict(label, target_states=['visible'])) for t in range(2)]
    folder = tmp_path/'subgoals'/'PickXtimes'
    folder.mkdir(parents=True)
    (folder/'episode_1.jsonl').write_text(''.join(json.dumps(frame) + '\n' for frame in frames))
    loaded = load_episode(tmp_path, 'PickXtimes', 1)
    assert [frame['frame_index'] for frame in loaded] == [0, 1]
    assert subgoal(loaded[1], 'online', 'grounded_front') == 'pick up the cube at <5, 6>'
    assert subgoal(loaded[0]) == 'pick up the cube at <front: [5, 6]; wrist: [7, 8]>'
    assert episodes(tmp_path) == [('PickXtimes', 1)]
    with pytest.raises(ValueError):
        subgoal(loaded[0], 'oracle', 'simple')
