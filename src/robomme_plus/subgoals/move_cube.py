"""Tool-use subgoals for MoveCube annotations (a label layer; the task keeps its generic subgoal).

The task deliberately scores one generic instruction, "Move the cube to the target using the
demonstrated method", for the whole attempt. For annotations the attempt is split by physical state:

1. until the demonstrated tool is grasped: ``pick up the hook at <>`` (stick, pan, ball; ``grasp the cue``);
2. while using it: e.g. ``use the hook to pull the cube at <> to the target at <>``;
3. ball only: after the ball is released on the ramp, ``remain static`` while it rolls into the cube.

Task success still switches to the task's own next label (``NO RECORD`` / ``All tasks completed``).
The planner clock in ``robomme_plus.subgoals.rules`` then lets the planner finish each movement (e.g. the lift
after grasping the tool). Only ``info['dual_subgoals']`` and the exported annotations use these labels;
``info['dual_subgoals_raw']`` keeps the task's generic one.
"""

import weakref

from robomme_plus.evaluation.grounding import CAMERAS, camera_segmentation, dual_grounding, is_held

_PHASES = weakref.WeakKeyDictionary()  # env -> per-phase "tool held / released" memory for the labels

GENERIC = 'move the cube to the target'
TOOL = {'hook': 'hook', 'poke': 'stick', 'scoop': 'pan', 'ball': 'ball', 'cue': 'cue'}
USE = {  # simple, grounded template, referents of the template's placeholders
    'hook': ('use the hook to pull the cube to the target',
             'use the hook to pull the cube at <> to the target at <>', ('cube', 'target')),
    'poke': ('use the stick to push the cube to the target',
             'use the stick to push the cube at <> to the target at <>', ('cube', 'target')),
    'scoop': ('use the pan to carry the cube to the target',
              'use the pan to carry the cube at <> to the target at <>', ('cube', 'target')),
    'ball': ('put the ball on the ramp to knock the cube to the target',
             'put the ball on the ramp at <> to knock the cube to the target at <>', ('ramp', 'target')),
    'cue': ('use the cue to strike the cube to the target',
            'use the cue to strike the cube at <> to the target at <>', ('cube', 'target')),
}


def pick_text(method):
    return 'grasp the cue' if method == 'cue' else f'pick up the {TOOL[method]}'


def tool_actor(native, method):
    if method in ('hook', 'poke', 'scoop'):
        return native.handheld[method]['handle']
    return native.ball if method == 'ball' else native.cue_link


def referent(native, name):
    return {'cube': native.cube, 'target': native.goal_site, 'ramp': native.ramp}[name]


def all_simple():
    """Every simple text this module can produce (for validators and action conversion)."""
    return {pick_text(method) for method in TOOL} | {use[0] for use in USE.values()}


def tool_subgoals(native, raw, labels):
    """Replace the generic MoveCube labels of one frame with tool-use ones; others pass through."""
    if getattr(native, 'task_name', None) != 'MoveCube':
        return labels
    method = native._required_method
    tool = tool_actor(native, method)
    phases = _PHASES.setdefault(native, {})  # kept here, never written onto the task env
    now = int(native.elapsed_steps.reshape(-1)[0]) if hasattr(native.elapsed_steps, 'reshape') else int(native.elapsed_steps)
    if now < phases.get('step', -1):
        phases.clear()  # a new episode
    phases['step'] = now
    phase = phases.setdefault(native._phase, {'held': False, 'released': False})
    holding = is_held(native, tool)
    phase['held'] |= holding
    phase['released'] |= method == 'ball' and phase['held'] and not holding
    masks = {view: camera_segmentation(raw, sensor) for view, sensor in CAMERAS.items()}
    id_map = getattr(native, 'segmentation_id_map', None) or {}
    result = dict(labels)
    for track, label in labels.items():
        if not str(label.get('simple', '')).lower().startswith(GENERIC):
            continue
        if phase['released']:
            new = {'simple': 'remain static', 'grounded': 'remain static', 'targets': []}
        elif not phase['held']:
            text = pick_text(method)
            new = dual_grounding(text, text + ' at <>', [tool], masks, id_map,
                                 held=(lambda target: is_held(native, target)) if track == 'online' else None)
        else:
            text, template, names = USE[method]
            new = dual_grounding(text, template, [referent(native, name) for name in names], masks, id_map,
                                 held=(lambda target: is_held(native, target)) if track == 'online' else None)
        result[track] = new
    return result
