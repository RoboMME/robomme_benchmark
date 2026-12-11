"""RoboMME-Plus subgoal rules: planner clock, fixed planner points, BinFill waits, button lift-offs."""
import numpy as np

from robomme_plus.subgoals.rules import (REST, STATIC, LiveSubgoalRules, annotate_timing, motion,
                                                   front_grounded, relabel_episode, relabeled, speeds)


def label(simple, point=None):
    targets = [] if point is None else [{'front': point, 'wrist': None}]
    grounded = simple if point is None else f'{simple} at <front: {point}>'
    return {'simple': simple, 'grounded': grounded, 'targets': targets}


def rows_for(labels):
    return [{'frame': index, 'demo': False, 'planner': dict(item), 'online': dict(item)} for index, item in enumerate(labels)]


def test_timing_uses_each_tracks_words_and_phase_not_pixels_or_an_offset():
    rows = rows_for([label('pick', [0, index]) for index in range(5)] + [label('drop')] * 3)
    for row in rows[2:6]:
        row['online'] = label('drop')
    rows[6]['online'] = label('wait')
    rows[7]['demo'] = True
    annotate_timing(rows)
    assert rows[2]['timing'] == {'planner': [0, 4], 'online': [2, 5]}
    assert rows[5]['timing'] == {'planner': [5, 6], 'online': [2, 5]}
    assert rows[6]['timing'] == {'planner': [5, 6], 'online': [6, 6]}
    assert rows[7]['timing'] == {'planner': [7, 7], 'online': [7, 7]}


def test_planner_points_fixed_per_subgoal_online_stays_live():
    rows = rows_for([label('pick up the cube', [10, 10]), label('pick up the cube', [12, 11]),
                     label('pick up the cube', None), label('place the cube', [50, 60]), label('place the cube', [52, 61])])
    relabel_episode('PickXtimes', rows, [True] * 5)
    assert [row['planner']['targets'] for row in rows[:3]] == [[{'front': [10, 10], 'wrist': None}]] * 3
    assert rows[2]['planner']['grounded'] == 'pick up the cube at <front: [10, 10]>'
    assert rows[4]['planner']['targets'][0]['front'] == [50, 60]  # a new subgoal takes its own first frame
    assert rows[1]['online']['targets'][0]['front'] == [12, 11] and rows[2]['online']['targets'] == []


def test_binfill_wait_is_remain_static_and_the_pick_point_comes_after_it():
    pick = [label('pick up the first red cube', None)] * 18 + [label('pick up the first red cube', [40, 41])] * 3
    rows = rows_for(pick + [label('put it into the bin', [5, 6])])
    moving = [True] + [False] * 17 + [True] * 4  # waiting for the cube on the conveyor, then moving
    relabel_episode('BinFill', rows, moving)
    assert [row['planner']['simple'] for row in rows[1:18]] == [STATIC] * 17
    assert all(row['online']['simple'] == STATIC and row['online']['targets'] == [] for row in rows[1:18])
    assert all(row['planner']['grounded'] == STATIC for row in rows[1:18])
    assert rows[18]['planner']['grounded'] == 'pick up the first red cube at <front: [40, 41]>'
    again = [dict(row) for row in rows]
    relabel_episode('BinFill', again, moving)  # re-running gives the same labels
    assert [row['planner']['simple'] for row in again] == [row['planner']['simple'] for row in rows]
    short = rows_for([label('pick up the first red cube', [1, 1])] * 12)  # a brief pause is not a wait
    relabel_episode('BinFill', short, [True] + [False] * 10 + [True])
    assert all(row['planner']['simple'] != STATIC for row in short)
    assert relabeled('BinFill', 'pick up the first red cube', STATIC)
    assert not relabeled('PickXtimes', 'pick up the cube', 'place the cube')


def test_short_remain_static_keeps_the_neighbouring_subgoal():
    rows = rows_for([label('press the button', [3, 3])] * 2 + [label(STATIC)] * 5 + [label('pick up the cube', [9, 9])]
                    + [label(STATIC)] * 16)
    relabel_episode('StopCube', rows, [True] * len(rows))
    assert [row['online']['simple'] for row in rows[:8]] == ['press the button'] * 7 + ['pick up the cube']
    assert all(row['planner']['simple'] == STATIC for row in rows[8:])  # 16 frames is long enough
    start = rows_for([label(STATIC)] * 3 + [label('pick up the cube', [9, 9])])
    relabel_episode('StopCube', start, [True] * 4)
    assert start[0]['planner']['simple'] == 'pick up the cube'  # nothing before it: take the next subgoal


def test_front_grounded_follows_the_final_label():
    assert front_grounded(label(STATIC)) == STATIC
    both = {'simple': 'put the cube on the target', 'grounded': 'put the cube on the target at <front: [66, 100]; wrist: [10, 20]>'}
    assert front_grounded(both) == 'put the cube on the target at <66, 100>'
    wrist = {'simple': 'pick up the cube', 'grounded': 'pick up the cube at <wrist: [10, 20]>'}
    assert front_grounded(wrist) == 'pick up the cube'


def test_button_press_includes_its_lift_off():
    rows = rows_for([label('press the button', [3, 3])] * 2 + [label(STATIC)] * 20 + [label('pick up the container', [9, 9])])
    moving = [True] * 4 + [False] * 18 + [True]
    relabel_episode('ButtonUnmask', rows, moving)
    assert [row['planner']['simple'] for row in rows] == ['press the button'] * 4 + [STATIC] * 18 + ['pick up the container']
    assert rows[3]['online']['grounded'] == 'press the button at <front: [3, 3]>'
    assert relabeled('ButtonUnmask', STATIC, 'press the button')


def test_live_rules_match_frame_by_frame():
    rules = LiveSubgoalRules('BinFill')
    q = np.zeros(7)
    out = rules({'planner': label('pick up the cube', [1, 2]), 'online': label('pick up the cube', [1, 2])}, 0, q, [0.04])
    assert out['planner']['targets'][0]['front'] == [1, 2]
    out = rules({'planner': label('pick up the cube', [3, 4]), 'online': label('pick up the cube', [3, 4])}, 0, q, [0.04])
    assert out['planner']['targets'][0]['front'] == [1, 2] and out['online']['targets'][0]['front'] == [3, 4]
    for _ in range(14):  # still frames 2..15
        out = rules({'planner': label('pick up the cube', None), 'online': label('pick up the cube', None)}, 0, q, [0.04])
    assert out['planner']['simple'] == 'pick up the cube'
    out = rules({'planner': label('pick up the cube', None), 'online': label('pick up the cube', None)}, 0, q, [0.04])
    assert out['planner']['simple'] == STATIC and out['online']['simple'] == STATIC


def test_live_short_remain_static_keeps_the_last_subgoal():
    rules = LiveSubgoalRules('StopCube')
    move, wait = label('move to the top of the button', [2, 2]), label(STATIC)
    rules({'planner': move, 'online': move}, 0, np.zeros(7), [])
    outs = [rules({'planner': wait, 'online': wait}, 1, np.zeros(7), []) for _ in range(16)]
    assert all(out['online']['simple'] == 'move to the top of the button' for out in outs[:15])
    assert outs[15]['online']['simple'] == STATIC and outs[15]['planner']['simple'] == STATIC


def test_motion_flags_arm_or_gripper():
    q = np.zeros((4, 7)); q[2, 0] = 0.01
    g = np.zeros((4, 1)); g[3, 0] = 0.01
    assert motion(q, g).tolist() == [False, False, True, True]  # frame 0 follows frame 1


def test_shared_planner_online_dict_keeps_online_live():
    shared = [label('pick up the container', [5, 5]), label('pick up the container', [7, 8])]
    rows = [{'frame': i, 'demo': False, 'planner': item, 'online': item} for i, item in enumerate(shared)]
    relabel_episode('ButtonUnmask', rows, [True, True])
    assert rows[1]['planner']['targets'][0]['front'] == [5, 5] and rows[1]['online']['targets'][0]['front'] == [7, 8]
    rules = LiveSubgoalRules('ButtonUnmask')
    first = label('pick up the container', [5, 5])
    rules({'planner': first, 'online': first}, 3, np.zeros(7), [0.0])
    second = label('pick up the container', [7, 8])
    out = rules({'planner': second, 'online': second}, 3, np.ones(7), [0.0])
    assert out['planner']['targets'][0]['front'] == [5, 5] and out['online']['targets'][0]['front'] == [7, 8]


def test_planner_finishes_the_movement_online_switches_on_the_state():
    # grasped and lifted a little at frame 3, the lift ends at frame 5; the gripper opens at rest at frame 7
    rows = rows_for([label('pick up the cube', [1, 1])] * 3 + [label('put it into the bin', [9, 9])] * 4
                    + [label('pick up the next cube', [4, 4])] * 2)
    speed = [0.01, 0.01, 0.01, 0.02, 0.01, 0.001, 0.0005, 0.0001, 0.01]
    relabel_episode('BinFill', rows, [True] * 9, speed)
    assert [row['planner']['simple'] for row in rows] == ['pick up the cube'] * 5 + ['put it into the bin'] * 2 + ['pick up the next cube'] * 2
    assert [row['online']['simple'] for row in rows] == ['pick up the cube'] * 3 + ['put it into the bin'] * 4 + ['pick up the next cube'] * 2
    assert rows[4]['planner']['grounded'] == 'pick up the cube at <front: [1, 1]>'
    assert rows[5]['planner']['targets'][0]['front'] == [9, 9]  # the new subgoal is grounded where it starts
    demo = rows_for([label('pick up the cube')] * 2 + [label('put it into the bin')] * 2)
    demo[2]['demo'] = True  # never carried across the demonstration/execution boundary
    relabel_episode('PickXtimes', demo, [True] * 4, [0.01] * 4)
    assert demo[2]['planner']['simple'] == 'put it into the bin'


def test_speeds_take_the_arm_or_the_gripper():
    q = np.zeros((3, 7)); q[1:, 0] = 0.01
    g = np.zeros((3, 2)); g[2, 1] = 0.005
    assert np.allclose(speeds(q, g), [0.01, 0.01, 0.005])


def test_live_planner_clock_holds_until_rest():
    rules = LiveSubgoalRules('PickXtimes')
    pick, put = label('pick up the cube', [1, 1]), label('put it on the target', [6, 6])
    q = np.zeros(7)
    rules({'planner': pick, 'online': pick}, 0, q, [0.0, 0.0])
    out = rules({'planner': put, 'online': put}, 1, q + 0.01, [0.0, 0.0])  # switched while lifting
    assert out['planner']['simple'] == 'pick up the cube' and out['online']['simple'] == 'put it on the target'
    out = rules({'planner': put, 'online': put}, 1, q + 0.02, [0.0, 0.0])
    assert out['planner']['simple'] == 'pick up the cube'
    out = rules({'planner': put, 'online': put}, 1, q + 0.02 + REST / 10, [0.0, 0.0])  # the lift has ended
    assert out['planner']['simple'] == 'put it on the target' and out['planner']['targets'][0]['front'] == [6, 6]


def test_grasped_object_keeps_its_point_from_before_the_grasp():
    free = dict(label('pick up the cube', [30, 40]), target_states=['visible'])
    held = {'simple': 'pick up the cube', 'grounded': 'pick up the cube', 'targets': [{'front': None, 'wrist': None}],
            'target_states': ['held']}
    rows = [{'frame': i, 'demo': False, 'planner': dict(item), 'online': dict(item)} for i, item in enumerate([free, held, held])]
    relabel_episode('PickXtimes', rows, [True] * 3)
    assert rows[2]['online']['grounded'] == 'pick up the cube at <front: [30, 40]>'
    assert rows[2]['online']['targets'] == [{'front': [30, 40], 'wrist': None}] and rows[2]['online']['target_states'] == ['held']
    rules = LiveSubgoalRules('PickXtimes')
    rules({'planner': free, 'online': free}, 0, np.zeros(7), [0.0, 0.0])
    out = rules({'planner': free, 'online': held}, 0, np.zeros(7), [0.0, 0.0])
    assert out['online']['grounded'] == 'pick up the cube at <front: [30, 40]>'


def test_planner_clock_needs_a_rest_before_the_next_subgoal():
    rows = rows_for([label('a')] * 2 + [label('b')] * 2 + [label('c')] * 3)
    relabel_episode('RouteStick', rows, [True] * 7, [0.01] * 6 + [0.0001])
    # a→b: the movement runs into c without a rest, so it is not delayed; b→c: it ends at the last frame
    assert [row['planner']['simple'] for row in rows] == ['a'] * 2 + ['b'] * 4 + ['c']


def test_planner_clock_never_swallows_a_short_subgoal():
    rows = rows_for([label('swing')] * 2 + [label('put')] * 2 + [label('press')] * 2)
    relabel_episode('SwingXtimes', rows, [True] * 6, [0.01] * 4 + [0.0001, 0.01])  # rest exactly at the next switch
    assert [row['planner']['simple'] for row in rows] == ['swing'] * 2 + ['put'] * 2 + ['press'] * 2


def test_planner_press_lasts_until_the_gripper_is_back_up():
    # approach (0-1), press down (2-3), dwell at the bottom (4), lift (5-7), rest on top (8); online switches at 3
    rows = rows_for([label('press the first button', [5, 5])] * 3 + [label('press the second button', [6, 6])] * 7)
    speed = [0.01, 0.01, 0.02, 0.02, 0.001, 0.02, 0.02, 0.01, 0.0005, 0.01]
    height = [0.15, 0.15, 0.08, 0.03, 0.024, 0.05, 0.10, 0.14, 0.148, 0.148]
    relabel_episode('ButtonUnmaskSwap', rows, [True] * 10, speed, height)
    assert [row['planner']['simple'] for row in rows] == ['press the first button'] * 8 + ['press the second button'] * 2
    rows = rows_for([label('press the first button', [5, 5])] * 3 + [label('press the second button', [6, 6])] * 7)
    relabel_episode('ButtonUnmaskSwap', rows, [True] * 10, speed)  # without heights: the dwell ends it
    assert [row['planner']['simple'] for row in rows][:5] == ['press the first button'] * 4 + ['press the second button']
    rules, q = LiveSubgoalRules('ButtonUnmaskSwap'), np.zeros(7)
    first, second = label('press the first button', [5, 5]), label('press the second button', [6, 6])
    shown = []
    for frame in range(10):
        q = q + speed[frame] / np.sqrt(7)
        labels = first if frame < 3 else second
        shown.append(rules({'planner': labels, 'online': labels}, 0 if frame < 3 else 1, q, [], height[frame])['planner']['simple'])
    assert shown == ['press the first button'] * 8 + ['press the second button'] * 2


def test_stopcube_press_starts_when_the_gripper_starts_moving_down():
    press = 'press the button to stop the cube on the target'
    early = rows_for([label(STATIC)] * 20 + [label(press, [4, 4])] * 6)  # evaluator switched before the motion
    relabel_episode('StopCube', early, [False] * 22 + [True] * 4)
    assert [row['online']['simple'] for row in early].index(press) == 22
    late = rows_for([label(STATIC)] * 20 + [label(press, [4, 4])] * 6)  # the arm moved first
    relabel_episode('StopCube', late, [False] * 17 + [True] * 9)
    assert [row['planner']['simple'] for row in late].index(press) == 17
    rules = LiveSubgoalRules('StopCube')
    wait, push = label(STATIC), label(press, [4, 4])
    shown = [rules({'planner': lab, 'online': lab}, 1 if lab is wait else 2, np.full(7, 0.01 * max(0, i - 21)), [])
             ['online']['simple'] for i, lab in enumerate([wait] * 20 + [push] * 6)]
    assert shown.index(press) > 20  # live: held until the arm has started moving


def test_planner_points_follow_a_moving_target_every_ten_frames():
    rows = rows_for([label('pick up the cube', [50, 10 + i]) for i in range(25)])  # a cube on a conveyor
    relabel_episode('BinFill', rows, [True] * 25)
    fronts = [row['planner']['targets'][0]['front'][1] for row in rows]
    assert fronts[:10] == [10] * 10 and fronts[10:20] == [20] * 10 and fronts[20:] == [30] * 5
    assert [row['online']['targets'][0]['front'][1] for row in rows] == list(range(10, 35))
    still = rows_for([label('pick up the cube', [50, 10 + (i % 2)]) for i in range(25)])  # 1 px jitter
    relabel_episode('BinFill', still, [True] * 25)
    assert {row['planner']['targets'][0]['front'][1] for row in still} == {10}
    held = rows_for([label('pick up the cube', [50, 10 + i]) for i in range(25)])
    for row in held[5:]:
        row['online'] = dict(row['online'], target_states=['held'])
    relabel_episode('BinFill', held, [True] * 25)
    assert {row['planner']['targets'][0]['front'][1] for row in held} == {10}  # grasped: not refreshed
    rules = LiveSubgoalRules('BinFill')
    shown = [rules({'planner': lab, 'online': lab}, 0, np.full(7, 0.01 * i), [])['planner']['targets'][0]['front'][1]
             for i, lab in enumerate(label('pick up the cube', [50, 10 + i]) for i in range(25))]
    assert shown == fronts


def test_move_cube_tool_subgoals_replace_the_generic_task_subgoal():
    from robomme_plus.subgoals.move_cube import all_simple, pick_text
    assert {'pick up the hook', 'grasp the cue', 'use the pan to carry the cube to the target'} <= all_simple()
    assert pick_text('poke') == 'pick up the stick'
    assert relabeled('MoveCube', 'Move the cube to the target using the demonstrated method', 'pick up the hook')
    assert not relabeled('MoveCube', 'Move the cube to the target using the demonstrated method', 'pick up the cube')


def test_planner_wrist_point_is_refreshed_every_ten_frames_too():
    def frame(i):  # a still object seen by the front camera; the wrist camera moves with the arm
        return {'simple': 'pick up the cube', 'grounded': f'pick up the cube at <front: [50, 10]; wrist: [100, {100 + 2 * i}]>',
                'targets': [{'front': [50, 10], 'wrist': [100, 100 + 2 * i]}]}
    rows = rows_for([frame(i) for i in range(25)])
    relabel_episode('PickXtimes', rows, [True] * 25)
    wrists = [row['planner']['targets'][0]['wrist'][1] for row in rows]
    assert wrists[:10] == [100] * 10 and wrists[10:20] == [120] * 10 and wrists[20:] == [140] * 5
    assert rows[15]['planner']['grounded'] == 'pick up the cube at <front: [50, 10]; wrist: [100, 120]>'
    assert {row['planner']['targets'][0]['front'][1] for row in rows} == {10}


def test_live_labels_carry_all_three_forms():
    rules = LiveSubgoalRules('PickXtimes')
    both = {'simple': 'pick up the cube', 'grounded': 'pick up the cube at <front: [5, 6]; wrist: [7, 8]>',
            'targets': [{'front': [5, 6], 'wrist': [7, 8]}]}
    out = rules({'planner': both, 'online': both}, 0, np.zeros(7), [])
    for track in ('planner', 'online'):
        assert (out[track]['simple'], out[track]['grounded_front']) == ('pick up the cube', 'pick up the cube at <5, 6>')
        assert out[track]['grounded'] == 'pick up the cube at <front: [5, 6]; wrist: [7, 8]>'


def test_planner_put_down_lasts_until_the_gripper_is_back_up():
    # lower (0-2), release and pause at the bottom (3-5, online already switched at 3), lift (6-8), rest (9)
    rows = rows_for([label('put down the container', [5, 5])] * 3 + [label('pick up the container', [6, 6])] * 9)
    speed = [0.01, 0.01, 0.01, 0.0005, 0.0002, 0.0002, 0.02, 0.02, 0.01, 0.0005, 0.01, 0.01]
    height = [0.12, 0.09, 0.07, 0.07, 0.07, 0.07, 0.09, 0.12, 0.145, 0.147, 0.15, 0.16]
    relabel_episode('VideoUnmaskSwap', rows, [True] * 12, speed, height)
    assert [row['planner']['simple'] for row in rows] == ['put down the container'] * 9 + ['pick up the container'] * 3
    assert [row['online']['simple'] for row in rows][3] == 'pick up the container'
    high = rows_for([label('put it into the bin', [5, 5])] * 3 + [label('pick up the cube', [6, 6])] * 3)
    relabel_episode('BinFill', high, [True] * 6, [0.01, 0.01, 0.01, 0.0005, 0.01, 0.01], [0.15, 0.18, 0.2, 0.2, 0.2, 0.2])
    assert high[3]['planner']['simple'] == 'pick up the cube'  # released high above the bin: nothing to lift


def test_planner_put_down_hold_covers_a_following_remain_static():
    rows = rows_for([label('put the ball on the ramp', [5, 5])] * 3 + [label(STATIC)] * 18 + [label('NO RECORD')] * 4)
    speed = [0.01] * 3 + [0.0001] * 2 + [0.02] * 18 + [0.0001] * 2
    height = [0.06] * 5 + [0.06 + 0.01 * k for k in range(18)] + [0.24] * 2
    relabel_episode('MoveCube', rows, [True] * 25, speed, height)
    # the lift (frames 5-22) runs past the task's success marker; the put lasts until it rests at 23
    assert [row['planner']['simple'] for row in rows] == ['put the ball on the ramp'] * 23 + ['NO RECORD'] * 2
    assert [row['online']['simple'] for row in rows][3] == STATIC
