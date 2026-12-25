"""Training-study menus: choices describe actions, never the current answer."""

from dataclasses import dataclass

import weakref

import numpy as np

from robomme_plus.evaluation.grounding import CAMERAS, MIN_VISIBLE_PIXELS, camera_segmentation

PICK_CUBE = 'pick up the cube'
PLACE_CUBE = 'place the cube on the target'
MENUS = {
    'PickXtimes': {'pick': PICK_CUBE, 'place': PLACE_CUBE, 'press': 'press the button to stop'},
    'StopCube': {'prepare': 'move to the top of the button to prepare', 'stop': 'press button to stop the cube'},
    'VideoRepick': {'pick': 'pick up the object', 'drop': 'put it down', 'press': 'press the button to finish'},
    'PickHighlight': {'press': 'press button', 'pick': 'pick up the highlighted cube',
                      'drop': 'place the cube onto the table'},
    'BinFill': {'pick': PICK_CUBE, 'bin': 'put it into the bin',
                'drop': 'put it down', 'press': 'press the button'},
    'SwingXtimes': {'pick': PICK_CUBE, 'swing': 'move to the top of the target',
                    'drop': 'put the cube on the table', 'press': 'press the button'},
    'PatternLock': {'node': 'move to the grid node'},
    'RouteStick': {'start': 'move to the starting target',
                   'clockwise': 'move to the target by circling around the board clockwise',
                   'counterclockwise': 'move to the target by circling around the board counterclockwise'},
    'InsertPeg': {'grasp_end': 'pick up the peg by grasping one end', 'insert_left': 'insert the peg from the left side',
                  'insert_right': 'insert the peg from the right side'},
    'MoveCube': {method: f'move the cube to the target using the {method} method'
                 for method in ('hook', 'poke', 'scoop', 'ball', 'cue')},
}
for task in ('VideoPlaceOrder', 'VideoPlaceButton'):
    MENUS[task] = {'pick': PICK_CUBE, 'place': PLACE_CUBE, 'press': 'press the button'}
for task in ('ButtonUnmask', 'ButtonUnmaskSwap', 'VideoUnmask', 'VideoUnmaskSwap'):
    MENUS[task] = {'lift': 'pick up the container', 'drop': 'put down the container'}
    if task.startswith('Button'):
        MENUS[task]['press'] = 'press the button'
WAIT_STEPS = (16, 32)
DEFAULT_WAIT_STEPS = 16
for menu in MENUS.values():
    menu['wait'] = 'remain static'
    menu['home'] = 'back to home position'
NO_POINT = {'wait', 'drop', 'home'}


def parse_choice(task, action):
    if not isinstance(action, dict) or set(action) - {'choice', 'points', 'steps'}:
        raise ValueError('Expected {choice, points: {front: [row,col], wrist: [row,col]}}')
    choice = action.get('choice')
    if not isinstance(choice, str) or choice not in MENUS[task]:
        raise ValueError('Select a choice from the menu')
    if 'steps' in action and task == 'StopCube' and choice == 'wait':
        raise ValueError('StopCube waits use the next episode checkpoint; omit steps')
    if 'steps' in action and (choice != 'wait' or type(action['steps']) is not int or action['steps'] not in WAIT_STEPS):
        raise ValueError(f'Only wait takes a duration: choose one of {WAIT_STEPS} control steps')
    points = action.get('points', {})
    if not isinstance(points, dict) or set(points) - CAMERAS.keys():
        raise ValueError('Use front and/or wrist points')
    points = {key: value for key, value in points.items() if value is not None}
    if bool(points) == (choice in NO_POINT):
        raise ValueError('This choice takes no point' if points else 'Select a visible target in either view')
    for point in points.values():
        if (not isinstance(point, (tuple, list)) or len(point) != 2 or
                any(type(coord) is not int or coord < 0 for coord in point)):
            raise ValueError('A point must be two nonnegative pixel integers [row, col]')
    return choice, points


SNAP_RADIUS_PX = 8
SNAP_MARGIN_PX = 2


@dataclass
class TargetLock:
    actor: object
    matched_points: dict
    masks: dict
    segment_ids: list


def project(raw, sensor, world):
    """Pixel [row, col] of a world point in one camera of a saved frame, or None (off image/behind)."""
    params = (raw or {}).get('sensor_param', {}).get(sensor)
    if not params:
        return None
    camera = params['extrinsic_cv'] @ np.r_[np.asarray(world, float), 1.0]
    if camera[2] <= 1e-6:
        return None
    u, v, w = params['intrinsic_cv'] @ camera
    row, col = int(round(v / w)), int(round(u / w))
    mask = camera_segmentation(raw, sensor)
    if mask is None or not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]):
        return None
    return [row, col]


# Choices whose target may be clicked where it is even when the arm or the held object covers it:
# placement targets, buttons and drawing targets carry no hidden information. Objects to pick up
# (cubes, containers, pegs) must be visible to be selected.
COVERABLE = frozenset({'node', 'start', 'clockwise', 'counterclockwise', 'place', 'bin', 'swing',
                       'press', 'prepare', 'stop', 'insert_left', 'insert_right'})


def hidden_points(native, raw, candidates, choice='node'):
    """Projected centers of a choice's targets that a camera cannot see (e.g. behind the arm).

    Targets stay where the participant saw them, so a click on that spot selects the covered one."""
    if choice not in COVERABLE:
        return {}
    from robomme_plus.common.sim import position
    hidden = {}
    for view, sensor in CAMERAS.items():
        mask = camera_segmentation(raw, sensor)
        if mask is None:
            continue
        for part, actor in candidates:
            ids = [key for key, value in native.segmentation_id_map.items() if value is part]
            if int(np.isin(mask, ids).sum()) >= MIN_VISIBLE_PIXELS:
                continue
            point = project(raw, sensor, position(part, initial=False))
            if point is not None:
                hidden.setdefault(view, []).append((actor, point))
    return hidden


def disc(shape, point, radius=4):
    rows, cols = np.ogrid[:shape[0], :shape[1]]
    return (rows - point[0])**2 + (cols - point[1])**2 <= radius**2


def match_clicks(points, raw, id_map, candidates, hidden=None):
    """Resolve each view against visible instance silhouettes, not annotated goal centers.

    ``hidden`` ({view: [(actor, [row, col]), ...]}) lists projected centers of candidates that view
    cannot see; they are used only when no visible candidate is within the snap radius."""
    groups = {}
    for part, actor in candidates:
        ids = groups.setdefault(id(actor), (actor, set()))[1]
        ids.update(key for key, value in id_map.items() if value is part)
    lock = None
    for view, (row, col) in points.items():
        mask = camera_segmentation(raw, CAMERAS[view])
        if mask is None or not (0 <= row < mask.shape[0] and 0 <= col < mask.shape[1]):
            raise ValueError(f'Point outside the {view} image')
        matches = []
        for actor, ids in groups.values():
            visible = np.isin(mask, list(ids))
            rows, cols = np.nonzero(visible)
            if len(rows) < MIN_VISIBLE_PIXELS:
                continue
            squared = (rows - row)**2 + (cols - col)**2
            index = squared.argmin()
            matches.append((float(np.sqrt(squared[index])), actor, ids, visible,
                            [int(rows[index]), int(cols[index])]))
        matches.sort(key=lambda match: match[0])
        if (not matches or matches[0][0] > SNAP_RADIUS_PX) and (hidden or {}).get(view):
            matches = sorted(((float(np.hypot(point[0] - row, point[1] - col)), actor, set(), disc(mask.shape, point), point)
                              for actor, point in hidden[view]), key=lambda match: match[0])
        if not matches or matches[0][0] > SNAP_RADIUS_PX:
            raise ValueError(f'Select a visible, applicable object within {SNAP_RADIUS_PX} pixels in the {view} image')
        distance, actor, ids, visible, snapped = matches[0]
        if distance and len(matches) > 1 and matches[1][0] - distance <= SNAP_MARGIN_PX:
            raise ValueError(f'Select closer to one object: the {view} click is ambiguous')
        if lock is not None and lock.actor is not actor:
            raise ValueError('Front and wrist clicks identify different objects')
        if lock is None:
            lock = TargetLock(actor, {}, {}, sorted(int(key) for key in ids))
        lock.matched_points[view] = snapped
        lock.masks[view] = visible
    return lock


def resolve_clicks(points, raw, id_map, candidates):
    lock = match_clicks(points, raw, id_map, candidates)
    return lock.actor if lock else None


def candidates_for(native, choice):
    if choice == 'pick':
        actors = native.spawned_cubes if native.task_name == 'VideoRepick' else native.all_cubes
        return [(actor, actor) for actor in actors]
    if choice == 'lift':
        return [(actor, actor) for actor in native._permanence_actors]
    if native.task_name == 'MoveCube':
        return [(native.cube, native.cube)]
    if choice == 'grasp_end':
        return [(end, end) for end in (*native.peg_heads, *native.peg_tails)]
    if choice in ('insert_left', 'insert_right'):
        stand = native._imitation_stands['execution']
        return [(stand, stand)]
    if choice in ('node', 'start', 'clockwise', 'counterclockwise'):
        return [(node, node) for node in native.buttons_grid]
    if choice == 'bin':
        return [(native.board_with_hole, native.board_with_hole)]
    if choice == 'swing':
        return [(actor, actor) for actor in (native.target_right, native.target_left)]
    if choice == 'place' and native.task_name.startswith('VideoPlace'):
        return [(actor, actor) for actor in native.targets]
    if choice in ('place', 'stop'):
        return [(native.target, native.target)]
    if native.task_name.startswith('ButtonUnmask'):
        from robomme_plus.tasks.permanence.utils.tasks import buttons
        candidates = buttons(native)
    else:
        candidates = [native.button_left if native.task_name == 'VideoRepick' else native.button]
    return [(part, button) for button in candidates for part in getattr(button, 'links', [button])]


_CALIBRATED = weakref.WeakKeyDictionary()  # MoveCube env -> execution parameters of its demonstrated method


def _execution_parameters(native):
    """The demonstrated method's execution parameters, calibrated as the oracle does (on a clone)."""
    known = native.scene_parameters.get('oracle_parameters', {}).get('execution')
    if known is not None:
        return dict(known)
    if native not in _CALIBRATED:
        from robomme_plus.tasks.imitation.move_cube_support.reference import find_reference
        _CALIBRATED[native] = find_reference(native.scene_parameters, 'execution', control_mode=native.control_mode)
    return dict(_CALIBRATED[native])


def settle(env, planner, result, before=None, steps=2, patience=30):
    """Hold the reached pose until the task registers the arrival, then return.

    A node or route target is accepted only after the tip stays on it (a dwell, longer under the
    slow-activation variation), and the subgoal check runs after the move's last step. So hold at
    least ``steps`` control steps, and up to ``patience`` while the subgoal index has not advanced
    past ``before`` (the index when the command started).
    """
    import numpy as np
    if isinstance(result, int) and result == -1:
        return result
    native = env.unwrapped
    qpos = native.agent.robot.qpos.cpu().numpy()[0].copy()
    hold = {'position': qpos[None], 'velocity': np.zeros((1, qpos.size))}
    for step in range(patience):
        advanced = before is not None and int(getattr(native, 'current_task_index', -1)) > before
        if step >= steps and (advanced or before is None):
            break
        planner.follow_path(hold)
    return result


def execute_choice(env, planner, choice, actor, *, steps=DEFAULT_WAIT_STEPS):
    from robomme_plus.control import planning, study_motion

    native = env.unwrapped
    before = int(getattr(native, 'current_task_index', -1))
    if choice == 'home':
        return study_motion.return_home(native, planner)
    if choice == 'wait':
        study_motion.preserve_gripper(native, planner)
        joints = native.agent.robot.get_qpos()[0, :7].cpu().numpy()
        path = np.repeat(joints[None, :], steps, axis=0)
        return planner.follow_path({'position': path, 'velocity': np.zeros_like(path)})
    if native.task_name == 'MoveCube':
        from robomme_plus.tasks.imitation.move_cube_support.oracle import solve
        parameters = ({'fraction': .7, 'lateral_m': 0.} if choice == 'ball' else
                      {'duration_s': .18} if choice == 'cue' else {})
        if choice == native.scene_parameters['method']:
            parameters.update(_execution_parameters(native))
        return solve(env, planner, parameters, method=choice)
    if native.task_name == 'InsertPeg':
        from robomme_plus.common.sim import scalar
        for index, (head, tail) in enumerate(zip(native.peg_heads, native.peg_tails, strict=True)):
            for end, flag in ((head, -1), (tail, 1)):
                if choice == 'grasp_end' and end is actor:
                    return native.study_pick_peg(env, planner, index, 'execution', end_flag=flag)
                if choice.startswith('insert_') and scalar(native.agent.is_grasping(end)):
                    if native._imitation_grasp_reference is None:
                        raise ValueError('First grasp and lift a peg end')
                    reverse = (choice == 'insert_left') != (native.direction == -1)
                    return native.study_insert_peg(env, planner, index, 'execution', end_flag=flag, reverse_entry=reverse)
        raise ValueError('First select and grasp a peg end')
    if choice == 'start':
        from robomme_plus.common.sim import position
        from robomme_plus.tasks.imitation.utils.controllers import move_pose, start_drawing, upright_rotation
        if actor is native.selected_buttons[0]:  # the task's own starting move: descend until the tip draws
            start_drawing(native, planner)
            return settle(env, planner, None, before)
        start, orientation = native._trace_start_pose
        point = position(actor, initial=False).copy()
        point[2] = start[2]
        upright = upright_rotation(orientation)
        move_pose(planner, point + [0, 0, .10], upright)
        return settle(env, planner, move_pose(planner, point, upright), before)
    if choice in ('clockwise', 'counterclockwise'):
        from robomme_plus.tasks.imitation.route_stick import solve_swingonto_withDirection
        return settle(env, planner, solve_swingonto_withDirection(env, planner, target=actor, radius=.2, direction=choice), before)
    if choice in ('pick', 'lift'):
        return study_motion.tracked_pick(native, planner, actor, cover=choice == 'lift')
    if choice == 'place':
        if env.unwrapped.task_name.startswith('VideoPlace'):
            from robomme_plus.tasks.reference.utils.place_swaps import clocked_put
            return clocked_put(env, planner, target=actor)
        return study_motion.tracked_destination(native, planner, actor, choice)
    if choice == 'node':
        result = env.unwrapped._solve_swingonto(env, planner, target=actor)
        return settle(env, planner, result, before)
    if choice in ('bin', 'swing'):
        return study_motion.tracked_destination(native, planner, actor, choice)
    if choice == 'drop':
        return planning.solve_putdown_whenhold(env, planner, release_z=.01)
    if choice == 'press':
        return study_motion.press_button(env, planner, actor)
    raise ValueError('Unknown primitive')


def action_from_subgoal(task, annotation, *, demonstrated_method=None):
    """Convert an annotated frame into the same command a participant can submit."""
    name = annotation['simple'].lower()
    if task == 'MoveCube' and (name.startswith('move the cube') or 'cube_points' in annotation):
        # one command per method; it clicks the cube (tool-use annotation labels carry its points)
        cube = annotation.get('cube_points') or (annotation['targets'][0] if annotation['targets'] else {})
        if demonstrated_method not in MENUS[task] or not any(point is not None for point in cube.values()):
            return None
        return {'choice': demonstrated_method, 'points': cube}
    if task == 'RouteStick' and name.startswith('move '):
        choice = 'start' if 'starting' in name else name.rsplit(' ', 1)[-1]
    elif task == 'InsertPeg' and name.startswith('pick up the peg'):
        choice = 'grasp_end'
    elif task == 'InsertPeg' and name.startswith('insert the peg'):
        choice = 'insert_left' if 'left side' in name else 'insert_right'
    elif name.startswith(('static', 'remain static', 'wait ')):
        choice = 'wait'
    elif name.startswith('press'):
        choice = 'stop' if task == 'StopCube' else 'press'
    elif name.startswith('pick up'):
        choice = 'lift' if 'container' in name else 'pick'
    elif 'into the bin' in name:
        choice = 'bin'
    elif name.startswith(('put ', 'drop ')) or 'onto the table' in name:
        choice = 'drop'
    elif name.startswith('place '):
        choice = 'place'
    elif name.startswith('move ') and task in ('PatternLock', 'StopCube', 'SwingXtimes'):
        choice = {'PatternLock': 'node', 'StopCube': 'prepare', 'SwingXtimes': 'swing'}[task]
    else:
        return None
    if choice not in MENUS.get(task, {}) or annotation.get('unresolved'):
        return None
    targets = annotation['targets']
    if choice not in NO_POINT and (len(targets) != 1 or not any(targets[0].values())):
        return None
    return {'choice': choice, 'points': {} if choice in NO_POINT else targets[0]}
