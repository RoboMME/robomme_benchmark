"""Human-study commands: menus, click matching, hints and tracking (no physics)."""
from types import SimpleNamespace

import numpy as np
import pytest

from robomme_plus import BenchmarkEnvBuilder
from robomme_plus.control.choices import action_from_subgoal, parse_choice, resolve_clicks


def scene():
    cube, ring = object(), object()
    front, wrist = (np.zeros((16, 20), dtype=np.int32) for _ in range(2))
    front[1:5, 2:6], wrist[7:11, 12:16] = 7, 8
    raw = {'sensor_data': {'base_camera': {'segmentation': front[None, :, :, None]},
                           'hand_camera': {'segmentation': wrist[:, :, None]}}}
    native = SimpleNamespace(current_task_name='pick up the cube', current_subgoal_segment='pick at <>',
                             current_segment=cube, current_task_name_online='place the cube',
                             current_subgoal_segment_online='place at <>', current_segment_online=ring,
                             segmentation_id_map={7: cube, 8: ring})
    return native, raw, front, wrist


@pytest.mark.parametrize('task', ['BinFill', 'PickXtimes'])
def test_guided_hint_distinguishes_held_from_occluded(task):
    from scripts.plus_subgoals.human_study.episode import EpisodeRunner

    runner = SimpleNamespace(done=False, task=task, method=None, _covered_target=lambda label: None)
    label = dict(simple='pick up the cube', grounded='pick up the cube',
                 targets=[{'front': None, 'wrist': None}], target_states=['held'])
    hint = EpisodeRunner._hint(runner, {'dual_subgoals_raw': {'online': label}})
    assert hint['choice'] is None and hint['boxes'] == {}
    assert 'already holding' in hint['text'] and 'home' not in hint['text']
    label['target_states'] = ['not_visible']
    hint = EpisodeRunner._hint(runner, {'dual_subgoals_raw': {'online': label}})
    if task == 'BinFill':
        assert hint['choice'] == 'wait'
    else:
        assert 'out of view' in hint['text']


def test_clicks_must_identify_the_same_visible_candidate_not_an_oracle_target():
    native, raw, _, _ = scene()
    candidates = [(actor, actor) for actor in native.segmentation_id_map.values()]
    with pytest.raises(ValueError, match='different objects'):
        resolve_clicks({'front': [2, 3], 'wrist': [8, 13]}, raw, native.segmentation_id_map, candidates)
    with pytest.raises(ValueError, match='visible'):
        resolve_clicks({'wrist': [2, 3]}, raw, native.segmentation_id_map, candidates)
    with pytest.raises(ValueError, match='outside'):
        resolve_clicks({'wrist': [30, 3]}, raw, native.segmentation_id_map, candidates)
    assert resolve_clicks({'front': [2, 4]}, raw, native.segmentation_id_map, candidates) is candidates[0][1]


@pytest.mark.parametrize('action', [{'choice': 'pick'}, {'choice': 'other'}, {'choice': 'drop', 'points': {'front': [0, 0]}},
                                    {'choice': 'pick', 'points': {'side': [0, 0]}}, {'choice': 'pick', 'points': {'front': [True, 0]}}])
def test_reject_invalid_action(action):
    with pytest.raises(ValueError):
        parse_choice('VideoRepick', action)


def test_study_interface_splits_and_legacy_public_action_spaces_unchanged(tmp_path):
    from robomme_plus.evaluation.runtime import ACTION_SPACES, make_episode
    assert 'multi_choice' not in ACTION_SPACES
    # The held-out human baseline runs on test; oracle annotations stay training-only.
    assert BenchmarkEnvBuilder('PickXtimes', dataset='test', action_space='multi_choice').get_episode_num() == 50
    custom = tmp_path/'custom.json'
    custom.write_text('[]')
    with pytest.raises(ValueError, match='human-study interface'):
        BenchmarkEnvBuilder('PickXtimes', metadata_path=custom, action_space='multi_choice')
    with pytest.raises(ValueError, match='action_space'):
        make_episode('PickXtimes', seed=0, difficulty='easy', episode_metadata={}, action_space='multi_choice')
    with pytest.raises(ValueError, match='training development'):
        BenchmarkEnvBuilder('PickXtimes').make_env_for_episode(0, include_dual_subgoals=True)
    with pytest.raises(ValueError, match='training development'):
        BenchmarkEnvBuilder('PickXtimes', dataset='test', action_space='multi_choice').make_env_for_episode(
            0, include_dual_subgoals=True)


def test_every_task_has_a_nonprivileged_study_menu():
    from robomme_plus.control.choices import MENUS
    assert set(MENUS) == set(BenchmarkEnvBuilder.get_task_list())
    for task, menu in MENUS.items():
        assert {'wait', 'home'} <= menu.keys() and not {'look_left', 'look_right'} & menu.keys()
        assert BenchmarkEnvBuilder(task, dataset='train', action_space='multi_choice').get_episode_num() > 0


def test_study_labels_describe_subgoals_not_the_click_interface():
    from robomme_plus.control.choices import MENUS
    for task in ('PickXtimes', 'VideoPlaceOrder', 'VideoPlaceButton'):
        assert MENUS[task]['pick'] == 'pick up the cube'
        assert MENUS[task]['place'] == 'place the cube on the target'
    assert MENUS['VideoRepick']['pick'] == 'pick up the object'
    assert MENUS['PickHighlight']['pick'] == 'pick up the highlighted cube'
    for menu in MENUS.values():
        for label in menu.values():
            assert not {'selected', 'held', 'click'} & set(label.split())


def test_snap_matches_outline_not_centroid_and_rejects_uncertain_locks():
    from robomme_plus.control.choices import match_clicks
    native, raw, front, wrist = scene()
    first, second = native.segmentation_id_map.values()
    candidates = [(first, first), (second, second)]
    front.fill(0)
    front[2:13, 2:4] = 7
    front[2:13, 11:13] = 8
    wrist[3:7, 2:6] = 7
    lock = match_clicks({'front': [3, 5], 'wrist': [4, 4]}, raw, native.segmentation_id_map, candidates)
    assert lock.actor is first and lock.matched_points == {'front': [3, 3], 'wrist': [4, 4]}
    assert lock.segment_ids == [7]
    with pytest.raises(ValueError, match='ambiguous'):
        match_clicks({'front': [3, 7]}, raw, native.segmentation_id_map, candidates)
    front[2:13, 4:6] = 8
    assert resolve_clicks({'front': [3, 4]}, raw, native.segmentation_id_map, candidates) is second
    assert resolve_clicks({'front': [3, 4], 'wrist': [4, 4]}, raw, native.segmentation_id_map,
                          [(first, first), (second, first)]) is first
    front.fill(0)
    front[1, 1:4] = 7
    with pytest.raises(ValueError, match='visible'):
        resolve_clicks({'front': [1, 2]}, raw, native.segmentation_id_map, candidates)


@pytest.mark.parametrize('action', [{'choice': 'look_left'}, {'choice': 'home', 'steps': 16},
                                   {'choice': 'wait', 'steps': True}, {'choice': 'wait', 'steps': 10000}])
def test_wait_and_home_do_not_expand_the_spatial_menu(action):
    with pytest.raises(ValueError):
        parse_choice('PickXtimes', action)


def test_stopcube_checkpoints_and_fixed_wait_contract():
    from robomme_plus.control.stop_button import wait_checkpoints
    assert wait_checkpoints(0, 250, 27) == (100, 200, 223)
    assert wait_checkpoints(10, 235, 25) == (110, 210)
    assert wait_checkpoints(5, 83.5, 20) == (64,)
    assert parse_choice('StopCube', {'choice': 'wait'}) == ('wait', {})
    for steps in (16, 32):
        with pytest.raises(ValueError, match='checkpoint'):
            parse_choice('StopCube', {'choice': 'wait', 'steps': steps})
        assert parse_choice('BinFill', {'choice': 'wait', 'steps': steps}) == ('wait', {})
    for steps in (4, 8):
        with pytest.raises(ValueError):
            parse_choice('BinFill', {'choice': 'wait', 'steps': steps})


def test_tracking_discards_stale_path_but_keeps_actor_after_crossing():
    from robomme_plus.control.study_motion import follow_live_pose
    import sapien

    actor = SimpleNamespace(x=0.)
    goals, moves = [], []

    def plan(goal, dry_run):
        assert dry_run
        goals.append(goal.p[0])
        samples = np.full((12, 7), goal.p[0])
        return {'status': 'Success', 'position': samples, 'velocity': samples}

    def follow(path):
        moves.extend(path['position'][:, 0])
        actor.x = .05

    planner = SimpleNamespace(move_to_pose_with_screw=plan, follow_path=follow)
    read = lambda: sapien.Pose([actor.x, 0, 0])
    follow_live_pose(planner, read)
    assert goals == pytest.approx([0., .05])
    assert moves == pytest.approx([0.] * 6 + [.05] * 12)
    with pytest.raises(RuntimeError, match='timed out'):
        follow_live_pose(planner, read, max_steps=4)


def test_covered_target_is_clicked_where_it_projects_but_only_as_a_fallback():
    from robomme_plus.control.choices import match_clicks, project
    seg = np.zeros((32, 32), dtype=np.int32)
    seg[2:6, 2:6] = 5                                   # a visible candidate in the corner
    raw = {'sensor_data': {'base_camera': {'segmentation': seg}},
           'sensor_param': {'base_camera': {'intrinsic_cv': np.array([[10., 0, 16], [0, 10., 16], [0, 0, 1]]),
                                            'extrinsic_cv': np.hstack([np.eye(3), np.zeros((3, 1))])}}}
    assert project(raw, 'base_camera', [0., 0., 2.]) == [16, 16]       # straight ahead: image center
    assert project(raw, 'base_camera', [0., 0., -1.]) is None           # behind the camera
    visible, covered = object(), object()
    id_map = {5: visible}
    hidden = {'front': [(covered, [20, 20])]}
    lock = match_clicks({'front': [21, 19]}, raw, id_map, [(visible, visible), (covered, covered)], hidden)
    assert lock.actor is covered and lock.matched_points['front'] == [20, 20]
    lock = match_clicks({'front': [4, 4]}, raw, id_map, [(visible, visible), (covered, covered)], hidden)
    assert lock.actor is visible                         # a visible object always wins
    with pytest.raises(ValueError):
        match_clicks({'front': [28, 28]}, raw, id_map, [(visible, visible), (covered, covered)], hidden)


def test_conveyor_pace_matches_the_demonstrations_and_only_applies_to_a_conveyor():
    from robomme_plus.control.study_motion import conveyor_pace

    def limits(config):
        planner = SimpleNamespace(planner=SimpleNamespace(joint_vel_limits=np.full(7, .9), joint_acc_limits=np.full(7, .9)))
        conveyor_pace(SimpleNamespace(_counting=config and SimpleNamespace(config=config)), planner)
        assert np.array_equal(planner.planner.joint_vel_limits, planner.planner.joint_acc_limits)
        return set(planner.planner.joint_vel_limits.tolist())
    assert limits(dict(belt_speed_m_s=.05, arrival_mode='target_train')) == {2.}
    assert limits(dict(belt_speed_m_s=.05)) == {1.2}
    assert limits(dict(speed=1)) == limits(None) == {.9}  # not a conveyor scene: unchanged


def test_a_cube_leaving_the_belt_is_refused_before_planning(monkeypatch):
    from robomme_plus.control import study_motion

    pose = SimpleNamespace(sp=SimpleNamespace(q=[np.cos(.3), 0, 0, np.sin(.3)]))
    belt = study_motion.Belt(object(), SimpleNamespace(pose=pose), .0025, end=.5)
    monkeypatch.setattr(study_motion, 'step_number', lambda native: 0)
    monkeypatch.setattr(study_motion, 'position', lambda actor, initial=False: np.array([0., .49, .035]))
    monkeypatch.setattr(study_motion, 'plan', lambda *args: pytest.fail('planned a path to a cube that is gone'))
    with pytest.raises(RuntimeError, match='Could not reach the selected object'):
        study_motion.intercept(None, None, belt, .15, [0, 1, 0, 0])
    turns = [2*np.arctan2(q[2], q[1]) for q in belt.orientations()]
    assert np.isclose(turns[0], .6) and np.allclose(np.diff(np.sort(turns)), np.pi/2)  # least wrist turn first
