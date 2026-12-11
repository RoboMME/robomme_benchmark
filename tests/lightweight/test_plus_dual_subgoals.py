"""Per-frame, dual-camera subgoal grounding (``robomme_plus.evaluation.grounding``)."""
from types import SimpleNamespace

import numpy as np
import pytest

from robomme_plus.evaluation.grounding import frame_subgoals, planner_motion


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


def test_two_clocks_independent_visibility_and_no_latching():
    native, raw, front, wrist = scene()
    tracks = frame_subgoals(native, raw)
    assert tracks['planner']['targets'] == [{'front': [2, 3], 'wrist': None}]
    assert tracks['online']['targets'] == [{'front': None, 'wrist': [8, 13]}]
    wrist.fill(0)
    wrist[1:4, 1:4] = 8
    front.fill(0)
    front[9:12, 11:15] = 8
    assert frame_subgoals(native, raw)['online']['targets'] == [{'front': [10, 12], 'wrist': None}]


def test_online_held_referent_has_no_pixels_and_release_resumes_current_grounding():
    native, raw, front, wrist = scene()
    cube = native.current_segment
    native.current_task_name_online = native.current_task_name
    native.current_subgoal_segment_online = native.current_subgoal_segment
    native.current_segment_online = cube
    grasped = [None]
    native.agent = SimpleNamespace(is_grasping=lambda actor: np.array([actor is grasped[0]]))
    before = frame_subgoals(native, raw)
    assert before['online']['target_states'] == ['visible']
    grasped[0] = cube
    held = frame_subgoals(native, raw)
    assert held['planner'] == before['planner']
    assert held['online']['simple'] == before['online']['simple']
    assert held['online']['grounded'] == 'pick up the cube'
    assert held['online']['target_states'] == ['held']
    assert held['online']['targets'] == [{'front': None, 'wrist': None}]
    front.fill(0)
    wrist.fill(0)
    wrist[2:6, 4:8] = 7
    grasped[0] = None
    released = frame_subgoals(native, raw)['online']
    assert released['target_states'] == ['visible']
    assert released['targets'] == [{'front': None, 'wrist': [3, 5]}]
    wrist.fill(0)
    assert frame_subgoals(native, raw)['online']['target_states'] == ['not_visible']


def test_held_cube_does_not_suppress_placement_target_or_other_objects():
    native, raw, front, wrist = scene()
    cube = native.current_segment
    native.agent = SimpleNamespace(is_grasping=lambda actor: actor is cube)
    place = frame_subgoals(native, raw)['online']
    assert place['target_states'] == ['visible']
    assert place['grounded'] == 'place at <wrist: [8, 13]>'
    assert place['targets'] == [{'front': None, 'wrist': [8, 13]}]
    native.current_segment_online = lambda: [cube, native.segmentation_id_map[8]]
    native.current_task_name_online = 'Move the cube to the target using the demonstrated method'
    native.current_subgoal_segment_online = 'Move the cube at <> to the target at <> using the demonstrated method'
    mixed = frame_subgoals(native, raw)['online']
    assert mixed['target_states'] == ['held', 'visible']
    assert mixed['grounded'] == 'Move the cube to the target at <wrist: [8, 13]> using the demonstrated method'
    wrist.fill(0)
    wrist[1:5, 1:5] = 8
    assert frame_subgoals(native, raw)['online']['targets'][1]['wrist'] == [2, 2]


def test_grasp_of_another_link_suppresses_same_articulated_object_only():
    native, raw, _, _ = scene()
    tip, body = SimpleNamespace(), object()
    tip.articulation = SimpleNamespace(get_links=lambda: [tip, body])
    native.current_segment_online = tip
    native.segmentation_id_map[8] = tip
    native.agent = SimpleNamespace(is_grasping=lambda actor: actor is body)
    assert frame_subgoals(native, raw)['online']['target_states'] == ['held']
    native.current_segment_online = native.current_segment
    assert frame_subgoals(native, raw)['online']['target_states'] == ['visible']


def test_robot_without_grasp_detection_keeps_its_spatial_target():
    native, raw, _, _ = scene()

    def unsupported(actor):
        raise NotImplementedError

    native.agent = SimpleNamespace(is_grasping=unsupported)
    label = frame_subgoals(native, raw)['online']
    assert label['target_states'] == ['visible']
    assert label['targets'] == [{'front': None, 'wrist': [8, 13]}]


def test_active_solver_retains_its_referent_until_return_even_on_early_completion():
    native, raw, _, _ = scene()
    entry = dict(name=native.current_task_name, subgoal_segment='pick at <>', segment=native.current_segment)
    native.current_task_name = native.current_task_name_online
    native.current_segment = native.current_segment_online
    with pytest.raises(RuntimeError, match='interrupt'), planner_motion(native, 0, entry):
        labels = frame_subgoals(native, raw)
        assert labels['planner']['grounded'] == 'pick at <front: [2, 3]>'
        assert labels['online']['grounded'] == 'place at <wrist: [8, 13]>'
        native.current_task_name = 'All tasks completed'
        labels = frame_subgoals(native, raw)
        assert labels['planner']['simple'] == 'pick up the cube'
        assert labels['online']['simple'] == 'All tasks completed'
        raise RuntimeError('interrupt')
    assert frame_subgoals(native, raw)['planner']['targets'] == []


def test_export_resolves_repeated_text_in_recorded_order_not_current_replay_index():
    from robomme_plus.subgoals.export import recorded_plan

    native, raw, _, _ = scene()
    cube, ring = native.current_segment, native.current_segment_online
    native.task_list = [dict(name=name, segment=target, subgoal_segment='at <>', demonstration=demo)
                        for name, target, demo in [('pick', cube, True), ('drop', cube, True),
                                                   ('pick', ring, True), ('pick', cube, False)]]
    native.current_task_index = 2
    current = {'simple': 'pick', 'grounded': 'at <wrist: [8, 13]>', 'targets': [{'wrist': [8, 13], 'front': None}]}
    first, cursor = recorded_plan(native, raw, current, 'pick', True, -1, None)
    assert cursor == 0 and first['targets'] == [{'front': [2, 3], 'wrist': None}]
    assert recorded_plan(native, raw, current, 'pick', True, cursor, (True, 'pick')) == (first, 0)
    _, cursor = recorded_plan(native, raw, current, 'drop', True, cursor, (True, 'pick'))
    assert recorded_plan(native, raw, current, 'pick', True, cursor, (True, 'drop')) == (current, 2)
    execution, cursor = recorded_plan(native, raw, current, 'pick', False, 2, (True, 'pick'))
    assert cursor == 3 and execution == first


def test_multiple_ordered_referents_and_nonspatial():
    native, raw, front, wrist = scene()
    native.current_segment = [native.current_segment, native.current_segment_online]
    native.current_subgoal_segment = 'move from <> to <>'
    label = frame_subgoals(native, raw)['planner']
    assert label['grounded'] == 'move from <front: [2, 3]> to <wrist: [8, 13]>'  # only the views that see each target
    wrist.fill(0)  # the second target is now seen by no camera: the grounded subgoal falls back to the simple one
    label = frame_subgoals(native, raw)['planner']
    assert label['targets'][1] == {'front': None, 'wrist': None} and label['grounded'] == label['simple']
    native.current_task_name = native.current_subgoal_segment = 'remain static'
    label = frame_subgoals(native, raw)['planner']
    assert label['targets'] == []
