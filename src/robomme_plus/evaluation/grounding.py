"""Per-frame, visibility-aware subgoal grounding.

Upstream RoboMME fills each ``<>`` placeholder of the current grounded subgoal
with the front-camera pixel centroid ``<y, x>`` of the subgoal's object and then
latches it for the rest of the subgoal. Objects in this benchmark move (swapping
rings, conveyor cubes, swarms, containers) and can be hidden by boards,
containers, or the arm, so a latched point would be stale or would describe an
object the camera cannot see.

Here the point is recomputed on every frame from the rendered segmentation.
The legacy front-only string falls back to simple text on a missing object.
The dual-camera format instead preserves every independently visible point
in both cameras, marking missing views with None. Online referents confirmed
grasped by the simulator also have no points, with an explicit held state.
Planner points are latched separately by robomme_plus.subgoals.rules.
"""

import re
from contextlib import contextmanager

import numpy as np

PLACEHOLDER = re.compile(r"<[^>]*>")
MIN_VISIBLE_PIXELS = 10
CAMERAS = {"front": "base_camera", "wrist": "hand_camera"}


@contextmanager
def planner_motion(native, index, entry):
    """Identify the oracle call that emits the controls, independently of scoring."""
    previous = getattr(native, '_annotation_planner_motion', None)
    native._annotation_planner_motion = (index, entry)
    try:
        yield
    finally:
        native._annotation_planner_motion = previous


def label_sources(native):
    active = getattr(native, '_annotation_planner_motion', None)
    name = getattr(native, 'current_task_name', 'Unknown')
    template = getattr(native, 'current_subgoal_segment', None)
    segment = getattr(native, 'current_segment', None)
    planner = (getattr(native, 'current_task_index', -1), name, template, segment)
    if active is not None:
        index, entry = active
        planner = (index, entry['name'], entry.get('subgoal_segment'), entry.get('segment'))
    elif name == 'All tasks completed':
        planner = (planner[0], name, name, None)
    online = getattr(native, 'current_task_name_online', name)
    if name == 'All tasks completed':
        return planner, (None, name, name, None)
    return planner, (getattr(native, '_last_task_index', -1), online,
                     getattr(native, 'current_subgoal_segment_online', template if online == name else None),
                     getattr(native, 'current_segment_online', segment if online == name else None))


def subgoal_objects(segment):
    """Objects referenced by a subgoal; ``segment`` may be an actor, a list, or a callable."""
    if callable(segment) and not hasattr(segment, "name"):
        segment = segment()
    if segment is None:
        return []
    return list(segment) if isinstance(segment, (list, tuple)) else [segment]


def visible_center(mask):
    """Pixel centroid ``(y, x)`` of a boolean mask, or None if too few pixels are visible."""
    if int(mask.sum()) < MIN_VISIBLE_PIXELS:
        return None
    coords = np.argwhere(mask)
    return int(coords[:, 0].mean()), int(coords[:, 1].mean())


def fill_grounding(template, simple, objects, segmentation, id_map):
    """Return the grounded subgoal for one frame.

    ``template`` holds ``<>`` placeholders, filled in order by ``objects`` (one
    object fills every placeholder). Any invisible object yields ``simple``.
    """
    if not template:
        return template
    placeholders = PLACEHOLDER.findall(template)
    if not placeholders:
        return template
    if len(objects) == 1:
        objects = objects * len(placeholders)
    if len(objects) < len(placeholders) or segmentation is None:
        return simple
    points = []
    for target in objects[: len(placeholders)]:
        ids = [obj_id for obj_id, obj in id_map.items() if obj is target]
        center = visible_center(np.isin(segmentation, ids)) if ids else None
        if center is None:
            return simple
        points.append(f"<{center[0]}, {center[1]}>")
    pieces = iter(points)
    return PLACEHOLDER.sub(lambda _: next(pieces), template)


def front_segmentation(obs):
    return camera_segmentation(obs, "base_camera")


def camera_segmentation(obs, sensor):
    """Segmentation image of one camera (``base_camera`` front, ``hand_camera`` wrist)."""
    try:
        segmentation = obs["sensor_data"][sensor]["segmentation"]
    except (KeyError, TypeError):
        return None
    if segmentation is None:
        return None
    if hasattr(segmentation, "cpu"):
        segmentation = segmentation.cpu().numpy()
    segmentation = np.asarray(segmentation)
    if segmentation.ndim == 4 or (segmentation.ndim == 3 and segmentation.shape[0] == 1):
        segmentation = segmentation[0]
    return segmentation[..., 0] if segmentation.ndim == 3 else segmentation


def actor_point(actor, mask, id_map):
    ids = [key for key, value in id_map.items() if value is actor]
    if mask is None or not ids:
        return None
    center = visible_center(np.isin(mask, ids))
    return list(center) if center is not None else None


def is_held(native, target):
    """Contact-based grasp of this object, including other links of the same articulation."""
    grasp = getattr(getattr(native, 'agent', None), 'is_grasping', None)
    if grasp is None or target is None:
        return False
    articulation = getattr(target, 'articulation', None)
    parts = articulation.get_links() if articulation is not None else [target]
    for part in parts:
        try:
            held = grasp(part)
        except NotImplementedError:
            return False
        if bool(held.any() if hasattr(held, 'any') else held):
            return True
    return False


def dual_grounding(simple, template, segment, masks, id_map, held=None):
    """Ground each referent independently; online held referents deliberately have no pixels."""
    template = template or simple
    count = len(PLACEHOLDER.findall(template))
    objects = subgoal_objects(segment) if count else []
    if len(objects) == 1:
        objects *= count
    targets, states = [], []
    for index in range(count):
        target = objects[index] if index < len(objects) else None
        holding = target is not None and held is not None and held(target)
        points = {view: actor_point(target, mask, id_map) if target is not None and not holding else None
                  for view, mask in masks.items()}
        targets.append(points)
        states.append('held' if holding else 'visible' if any(p is not None for p in points.values()) else 'not_visible')

    def describe(points):  # only the views that see the target
        return '<' + '; '.join(f'{view}: {point}' for view, point in points.items() if point is not None) + '>'

    if 'not_visible' in states or (states and all(state == 'held' for state in states)):
        grounded = simple
    else:
        descriptions = iter(zip(targets, states))

        def replace(match):
            points, state = next(descriptions)
            return '' if state == 'held' else PLACEHOLDER.sub(lambda _: describe(points), match[0])

        grounded = re.sub(r'\s+\(target at <[^>]*>\)|(?:\s+at)?\s*<[^>]*>', replace, template)
    label = {"simple": simple, "grounded": grounded, "targets": targets}
    if held is not None:
        label['target_states'] = states
    return label


def press_target(native, simple, segment):
    """Ground "press the first button" on the button the oracle presses first.

    The two-button task grounds a fixed default button until a press happens, but the oracle presses
    ``buttons(env)`` in order, so the label pointed at the other button for the whole press. This is
    a label-layer correction; the task and its scoring still accept either order.
    """
    if simple != 'press the first button' or getattr(native, '_permanence_presses', None):
        return segment
    from robomme_plus.tasks.permanence.utils.tasks import button_cap, buttons
    pressable = buttons(native)
    return button_cap(native, pressable[0]) if len(pressable) == 2 else segment


def frame_subgoals(native, raw):
    """Read both clocks without advancing evaluation; use objects from the same clock as its text."""
    masks = {view: camera_segmentation(raw, sensor) for view, sensor in CAMERAS.items()}
    id_map = getattr(native, 'segmentation_id_map', None) or {}
    planner_source, online_source = label_sources(native)
    planner_index, name, template, segment = planner_source
    online_index, online, online_template, online_segment = online_source
    entries = getattr(native, 'task_list', ())

    def spatial_reference(index, simple, legacy_template, legacy_segment):
        if index is not None and 0 <= index < len(entries) and entries[index].get('name') == simple:
            entry = entries[index]
            if 'dual_segment' in entry:
                return entry.get('dual_template', simple + ' (target at <>)'), entry['dual_segment']
        return legacy_template, legacy_segment

    template, segment = spatial_reference(planner_index, name, template, segment)
    online_template, online_segment = spatial_reference(online_index, online, online_template, online_segment)
    segment, online_segment = press_target(native, name, segment), press_target(native, online, online_segment)
    planner = dual_grounding(name, template, segment, masks, id_map)
    return {'planner': planner, 'online': dual_grounding(
        online, online_template, online_segment, masks, id_map, held=lambda target: is_held(native, target))}
