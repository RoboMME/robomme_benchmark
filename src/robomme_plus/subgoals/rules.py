"""RoboMME-Plus subgoal label rules, on top of the per-frame dual-camera grounding.

They follow regular RoboMME (``robomme_env/utils/segmentation_utils.process_segmentation``) and
change only what RoboMME-Plus scenes need:

- **Planner** is the data-generation clock: one subgoal covers one complete planned movement. The
  online subgoal switches as soon as the task state is reached (e.g. the cube is grasped and lifted
  a little); the planner keeps the previous subgoal until that movement ends, i.e. until the arm and
  gripper come to rest (``REST``). Regular RoboMME gets this from ``solve_complete_eval``; the Plus
  recordings stored the state-detected name in both fields, so the planner clock is rebuilt here.
  A press and a put-down (put/place/drop: lower, release, move up) also need the gripper back up
  ``LIFT`` above their lowest point, since both pause at the bottom.
- **Planner** points are latched at the subgoal's first frame, as regular RoboMME does, and checked
  again every ``REFRESH_FRAMES`` frames: if a point changed by ``MOVED_PX`` or more in either camera (a
  conveyor cube or swapping targets in the front view; the wrist view whenever the gripper moves), or a
  view started or stopped seeing the target, the planner takes the current points. So the planner
  updates less often than online. A grasped target is not refreshed, and neither is the tail the
  planner clock adds after online has moved on. If no camera sees a target at the first frame, the
  grounded planner subgoal is the simple one until a refresh finds it.
- **Online** points stay live for visible, unheld targets. Once the referent is grasped (e.g. the
  cube of "pick up the cube at <>"), the point stays where it was just before the grasp, as regular
  RoboMME keeps a latched point; ``target_states`` still says ``held``.
- **BinFill**: while the robot waits for a conveyor cube during a pick (arm and gripper still for
  ``MIN_STATIC`` frames), the subgoal is ``remain static``.
- **ButtonUnmask(Swap)**: a press includes lifting back up; motion right after a press keeps the
  press label instead of ``remain static``.
- **StopCube**: the wait ends, and "press the button ..." starts, on the frame the gripper starts to
  move down (``ONSET_FRAMES`` consecutive moving frames), not when the evaluator happens to switch.
- A ``remain static`` shorter than ``MIN_STATIC`` frames is not a subgoal of its own: it keeps the
  subgoal before it (or, at the start of a phase, the one after it).
- ``front_grounded`` (stored as ``grounded_front``) gives each final label in the regular RoboMME front-camera-only form, so that
  line always agrees with the simple subgoal (``remain static`` stays ``remain static``).

``relabel_episode`` works on a whole recorded episode (it can label a wait from its first frame);
``LiveSubgoalRules`` applies the same rules frame by frame: a wait is recognised after
``MIN_STATIC`` still frames, and a ``remain static`` is shown once it has lasted ``MIN_STATIC`` frames.
"""

import copy
import re

import numpy as np

STILL = 1e-4  # joint-space motion per control step below which the arm counts as still
REST = 2e-3  # arm (joint-space norm) and gripper motion per step below which a planned movement has ended
LIFT = 0.03  # m; a press or put-down ends only once the gripper is back up this far above its lowest point
MIN_STATIC = 16  # frames; shorter waits are not labeled remain static
ONSET_FRAMES = 3  # consecutive moving frames that start a movement
REFRESH_FRAMES = 10  # the planner re-checks its points this often
MOVED_PX = 3  # pixels a point must change (front or wrist) before the planner point is updated
STATIC = 'remain static'
BUTTON_TASKS = ('ButtonUnmask', 'ButtonUnmaskSwap')


def static_label():
    return {'simple': STATIC, 'grounded': STATIC, 'targets': []}


def is_pick(label):
    return str(label.get('simple', '')).lower().startswith('pick up')


def is_press(label):
    return str(label.get('simple', '')).lower().startswith('press')


def is_put(label):
    """Put-down subgoals: lower, release the gripper, and move the gripper back up."""
    return str(label.get('simple', '')).lower().startswith(('put', 'place', 'drop'))


def motion(qpos, gripper):
    """Per-frame booleans: did the arm or the gripper move into this frame?"""
    qpos, gripper = np.asarray(qpos, float), np.asarray(gripper, float).reshape(len(qpos), -1)
    if len(qpos) < 2:
        return np.ones(len(qpos), bool)
    arm = np.linalg.norm(np.diff(qpos, axis=0), axis=1)
    grip = np.abs(np.diff(gripper, axis=0)).max(axis=1) if gripper.shape[1] else np.zeros(len(arm))
    moving = (arm >= STILL) | (grip >= STILL)
    return np.r_[moving[0], moving]  # the first frame has no predecessor: treat it like the next one


def speeds(qpos, gripper):
    """Per-frame motion into each frame: the larger of the arm's joint-space step and the gripper's."""
    qpos, gripper = np.asarray(qpos, float), np.asarray(gripper, float).reshape(len(qpos), -1)
    if len(qpos) < 2:
        return np.zeros(len(qpos))
    arm = np.linalg.norm(np.diff(qpos, axis=0), axis=1)
    grip = np.abs(np.diff(gripper, axis=0)).max(axis=1) if gripper.shape[1] else np.zeros(len(arm))
    speed = np.maximum(arm, grip)
    return np.r_[speed[0], speed]


def step_speed(previous, state, arm_joints=7):
    """``speeds`` for one step, from two concatenated ``[arm qpos, gripper qpos]`` states."""
    arm = float(np.linalg.norm(state[:arm_joints] - previous[:arm_joints]))
    grip = float(np.abs(state[arm_joints:] - previous[arm_joints:]).max()) if len(state) > arm_joints else 0.
    return max(arm, grip)


class Descent:
    """Bottom of the gripper's latest descent: a new descent starts when, after rising LIFT or more,
    the gripper goes down again (e.g. the carry after a grasp, then lowering to put the object down)."""

    TURN = 0.01  # m below the peak that counts as going down again

    def __init__(self):
        self.low = self.peak = None

    def update(self, height):
        if height is None:
            return self
        if self.low is None or height <= self.low:
            self.low = self.peak = height
        else:
            self.peak = max(self.peak, height)
            if self.peak - self.low >= LIFT and height < self.peak - self.TURN:
                self.low = self.peak = height  # going down again: a new descent
        return self

    def copy(self):
        other = Descent()
        other.low, other.peak = self.low, self.peak
        return other


def movement_ended(label, speed, height, low):
    """At rest; a press or put-down must also be lifted back up (both pause at the bottom first)."""
    if speed >= REST:
        return False
    lifts = is_press(label) or is_put(label)
    return not (lifts and height is not None and low is not None) or height >= low + LIFT


def planner_clock(rows, speed, height=None):
    """Hold each planner subgoal until the movement in progress at the online switch has ended.

    ``rows[i]['planner']`` arrive with the recorded timing (mostly the state-detected one). When the
    subgoal changes while the robot is still moving, the frames up to the end of that movement keep the
    previous planner label. The movement ends at the next rest; a press or a put-down (put, place,
    drop: lower, release, move up) ends at the first rest after the gripper has lifted back up (``height``: TCP height per frame, optional). A switch at rest
    (e.g. right after the gripper opened) is not delayed, and neither is one whose movement runs on into
    the next subgoal without ending (continuous stick drawing): there the end is unknown. A
    ``remain static`` right after the switch is the robot still finishing, so the hold may cover it
    entirely (e.g. MoveCube lifts after releasing the ball while the task already counts success).
    """
    texts = [row['planner'].get('simple') for row in rows]
    start = 0  # first frame of the current recorded planner run
    for index in range(1, len(rows)):
        if texts[index] == texts[index - 1] and rows[index]['demo'] == rows[index - 1]['demo']:
            continue
        previous_start, start = start, index
        if rows[index]['demo'] != rows[index - 1]['demo']:
            continue
        held = rows[index - 1]['planner']
        descent = Descent()
        for frame in range(previous_start, index) if height is not None else ():
            descent.update(height[frame])
        seen = [index]  # frames already fed to ``descent`` during the hold

        def ended(frame):
            if height is None:
                return movement_ended(held, speed[frame], None, None)
            while seen[0] <= frame:
                descent.update(height[seen[0]])
                seen[0] += 1
            return movement_ended(held, speed[frame], height[frame], descent.low)

        end = index
        while (end < len(rows) and not ended(end) and texts[end] == texts[index]
               and rows[end]['demo'] == rows[index]['demo']):
            end += 1
        within = (index < end < len(rows) and ended(end) and texts[end] == texts[index]
                  and rows[end]['demo'] == rows[index]['demo'])
        # a remain static right after a movement is the robot finishing it: the hold may cover all of it
        filler = end > index and texts[index] == STATIC
        if not (within or filler):
            continue  # ended already, or not within the new subgoal (it would be swallowed)
        for row in rows[index:end]:
            row['planner'] = copy.deepcopy(held)


def front_grounded(label):
    """The regular RoboMME grounded string (front camera only, ``<row, col>``) for a final label."""
    simple, grounded = label.get('simple', ''), label.get('grounded') or label.get('simple', '')
    groups = re.findall(r'<([^<>]*)>', grounded)
    if not groups:
        return grounded
    points = [re.search(r'front: \[(\d+), (\d+)\]', group) for group in groups]
    if not all(points):
        return simple  # some target is not seen by the front camera
    pieces = iter(f'<{match[1]}, {match[2]}>' for match in points)
    return re.sub(r'<[^<>]*>', lambda _: next(pieces), grounded)


def keep_grasped_point(label, before):
    """Online: a grasped referent keeps the point it had before the grasp (same subgoal)."""
    states = label.get('target_states') or []
    if (not states or 'held' not in states or before is None or before.get('simple') != label.get('simple')
            or len(before.get('targets', [])) != len(states)):
        return label
    targets = [copy.deepcopy(before['targets'][i]) if state == 'held' else label['targets'][i]
               for i, state in enumerate(states)]
    if not all(any(point is not None for point in target.values()) for target in targets):
        return label
    if len(re.findall(r'<[^<>]*>', before.get('grounded', ''))) != len(targets):
        return label
    groups = iter('<' + '; '.join(f'{view}: {point}' for view, point in target.items() if point is not None) + '>'
                  for target in targets)
    return dict(label, targets=targets, grounded=re.sub(r'<[^<>]*>', lambda _: next(groups), before['grounded']))


def press_starts_with_motion(rows, moving):
    """StopCube: move each remain static → press boundary to the start of the press descent."""
    for track in ('planner', 'online'):
        texts = [row[track].get('simple') for row in rows]
        for switch in range(1, len(rows)):
            if not (texts[switch - 1] == STATIC and is_press(rows[switch][track])
                    and rows[switch]['demo'] == rows[switch - 1]['demo']):
                continue
            start = switch - 1
            while start and texts[start - 1] == STATIC and rows[start - 1]['demo'] == rows[switch]['demo']:
                start -= 1
            stop = switch
            while stop < len(rows) and texts[stop] == texts[switch] and rows[stop]['demo'] == rows[switch]['demo']:
                stop += 1
            # the descent: the first sustained motion at or after the switch, extended back to where it began
            first = next((frame for frame in range(switch, stop - ONSET_FRAMES + 1)
                          if all(moving[frame:frame + ONSET_FRAMES])), None)
            if first is None:
                continue
            onset = first
            while onset - 1 > start and moving[onset - 1]:
                onset -= 1
            press, static = copy.deepcopy(rows[switch][track]), copy.deepcopy(rows[switch - 1][track])
            for frame in range(onset, switch):  # already moving down: pressing
                rows[frame][track] = copy.deepcopy(press)
            for frame in range(switch, onset):  # not moving yet: still waiting
                rows[frame][track] = copy.deepcopy(static)
            texts = [row[track].get('simple') for row in rows]


def merge_short_static(rows):
    """A remain static shorter than MIN_STATIC frames keeps its neighbouring subgoal (same phase)."""
    for track in ('planner', 'online'):
        start = None
        for index in range(len(rows) + 1):
            static = index < len(rows) and rows[index][track].get('simple') == STATIC and (
                start is None or rows[index]['demo'] == rows[start]['demo'])
            if static and start is None:
                start = index
            if not static and start is not None:
                if index - start < MIN_STATIC:
                    if start and rows[start - 1]['demo'] == rows[start]['demo']:
                        neighbour = rows[start - 1][track]
                    elif index < len(rows) and rows[index]['demo'] == rows[start]['demo']:
                        neighbour = rows[index][track]
                    else:
                        neighbour = None
                    for row in rows[start:index] if neighbour is not None else ():
                        row[track] = copy.deepcopy(neighbour)
                start = index if index < len(rows) and rows[index][track].get('simple') == STATIC else None


def relabeled(task, recorded, planner):
    """True when a planner text differs from the recorded H5 one only because of the rules above."""
    if recorded == STATIC:
        return True  # a short remain static merged into its neighbour
    if task == 'MoveCube' and recorded.lower().startswith('move the cube'):
        from robomme_plus.subgoals.move_cube import all_simple
        return planner in all_simple() | {STATIC}  # tool-use subgoals of the generic attempt
    if task == 'BinFill':
        return planner == STATIC and recorded.lower().startswith('pick up')
    if task in BUTTON_TASKS:
        return recorded == STATIC and planner.lower().startswith('press')
    return False


def annotate_timing(rows):
    """Inclusive, zero-based runs of each published instruction, separated at phase changes."""
    for track in ('planner', 'online'):
        start = 0
        for stop in range(1, len(rows) + 1):
            if (stop < len(rows) and rows[stop]['demo'] == rows[start]['demo'] and
                    rows[stop][track]['simple'] == rows[start][track]['simple']):
                continue
            for index in range(start, stop):
                rows[index].setdefault('timing', {})[track] = [start, stop - 1]
            start = stop


def target_moved(latched, current):
    """Did a referent's point change in either camera between a latched and a current label?

    Front and wrist are compared alike: the wrist camera moves with the arm, so its point changes
    whenever the gripper moves, and the planner takes the current one at each refresh.
    """
    old, new = latched.get('targets', []), current.get('targets', [])
    if current.get('grounded') == current.get('simple') and new:
        return False  # no usable view now: keep the latched points
    if len(old) != len(new):
        return True
    for before, now in zip(old, new):
        for view in set(before) | set(now):
            a, b = before.get(view), now.get(view)
            if (a is None) != (b is None):
                return True  # the view started or stopped seeing the target
            if a is not None and max(abs(a[0] - b[0]), abs(a[1] - b[1])) >= MOVED_PX:
                return True
    return False


def refreshable(planner, online):
    """The planner may take this frame's points: online agrees on the subgoal and holds nothing."""
    return planner.get('simple') == online.get('simple') and 'held' not in (online.get('target_states') or [])


def freeze_planner(rows):
    """Latch planner points per subgoal; every REFRESH_FRAMES frames take new ones if a target moved."""
    latched = key = None
    for row in rows:
        label = row['planner']
        if key != (row.get('demo'), label.get('simple')):
            key, latched, age = (row.get('demo'), label.get('simple')), copy.deepcopy(label), 0
            continue
        age += 1
        if age % REFRESH_FRAMES == 0 and refreshable(label, row['online']) and target_moved(latched, label):
            latched = copy.deepcopy(label)
            continue
        label['targets'], label['grounded'] = copy.deepcopy(latched.get('targets', [])), latched.get('grounded')


def relabel_episode(task, rows, moving, speed=None, height=None):
    """Apply the RoboMME-Plus rules to one recorded episode (rows aligned with ``moving``/``speed``).

    ``rows`` must carry the per-frame labels as recorded (both tracks on the state-detected clock).
    The planner clock is rebuilt first; waits and lift-offs are relabeled next, so a pick's fixed
    planner point is taken when the robot starts moving to it (after the wait), not while the cube
    is still arriving.
    """
    for row in rows:  # frame_subgoals reuses one dict for both tracks when they agree: never alias them
        if row['planner'] is row['online']:
            row['online'] = copy.deepcopy(row['online'])
    if speed is not None:
        planner_clock(rows, speed, height)
    for index in range(1, len(rows)):
        if rows[index]['demo'] == rows[index - 1]['demo']:
            rows[index]['online'] = keep_grasped_point(rows[index]['online'], rows[index - 1]['online'])
    if task == 'BinFill':
        start = None
        for index in range(len(rows) + 1):
            planner = rows[index]['planner'] if index < len(rows) else {}
            # a pick, or a frame an earlier pass already relabeled (so re-running is stable)
            waiting = index < len(rows) and not moving[index] and (is_pick(planner) or planner.get('simple') == STATIC)
            if waiting and start is None:
                start = index
            if not waiting and start is not None:
                if index - start >= MIN_STATIC:
                    for row in rows[start:index]:
                        row['planner'], row['online'] = static_label(), static_label()
                start = None
    if task in BUTTON_TASKS:
        press = {}
        for index, row in enumerate(rows):
            for track in ('planner', 'online'):
                label = row[track]
                if is_press(label):
                    press[track] = copy.deepcopy(label)
                elif label.get('simple') == STATIC and track in press and moving[index]:
                    row[track] = copy.deepcopy(press[track])  # still lifting off the button
                else:
                    press.pop(track, None)  # the press has ended
    if task == 'StopCube':
        press_starts_with_motion(rows, moving)
    merge_short_static(rows)
    freeze_planner(rows)
    return rows


class LiveSubgoalRules:
    """The same rules for live ``info['dual_subgoals']``, one frame at a time."""

    def __init__(self, task):
        self.task = task
        self.planner_key = self.planner_first = None
        self.last_state = None
        self.still = 0
        self.press = {}
        self.raw_planner = self.held_planner = self.last_planner = None
        self.descent, self.held_descent = Descent(), None  # gripper descents of the current / held subgoal
        self.static_run = {'planner': 0, 'online': 0}
        self.shown = {}
        self.shown_online = None
        self.moving_run = 0
        self.previous_text, self.static_shown = {}, {}

    def __call__(self, labels, native_task_index, qpos, gripper, height=None):
        labels = {track: copy.deepcopy(label) for track, label in labels.items()}  # the tracks may share one dict
        recorded_static = {track: label.get('simple') == STATIC for track, label in labels.items()}
        state = np.r_[np.ravel(qpos), np.ravel(gripper)].astype(float)
        moving = self.last_state is None or np.abs(state - self.last_state).max() >= STILL
        speed = 0. if self.last_state is None else step_speed(self.last_state, state, np.ravel(qpos).size)
        self.last_state = state
        self.still = 0 if moving else self.still + 1
        raw = (native_task_index, labels['planner'].get('simple'))  # planner clock: finish the movement
        if raw != self.raw_planner:
            held = self.descent.copy().update(height)  # the finishing movement continues from here
            self.descent = Descent().update(height)
            if (self.raw_planner is not None and self.held_planner is None and self.last_planner is not None
                    and not movement_ended(self.last_planner[1], speed, height, held.low)):
                self.held_planner, self.held_descent = self.last_planner, held
            elif self.held_planner is not None:
                self.held_planner = None  # a second switch: stop holding the first subgoal
            self.raw_planner = raw
        else:
            self.descent.update(height)
            if self.held_planner is not None:
                self.held_descent.update(height)
                if movement_ended(self.held_planner[1], speed, height, self.held_descent.low):
                    self.held_planner = None
        if self.held_planner is not None:
            labels['planner'], native_task_index = copy.deepcopy(self.held_planner[1]), self.held_planner[0]
        if self.task == 'BinFill' and self.still >= MIN_STATIC:
            for track in ('planner', 'online'):
                if is_pick(labels[track]):
                    labels[track] = static_label()
        if self.task in BUTTON_TASKS:
            for track in ('planner', 'online'):
                label = labels[track]
                if is_press(label):
                    self.press[track] = copy.deepcopy(label)
                elif label.get('simple') == STATIC and track in self.press and moving:
                    labels[track] = copy.deepcopy(self.press[track])
                else:
                    self.press.pop(track, None)
        labels['online'] = keep_grasped_point(labels['online'], self.shown_online)
        self.shown_online = copy.deepcopy(labels['online'])
        self.moving_run = self.moving_run + 1 if moving else 0
        if self.task == 'StopCube':  # the press starts when the gripper starts to move down
            for track in ('planner', 'online'):
                previous = self.previous_text.get(track)
                if (is_press(labels[track]) and previous == STATIC and self.moving_run < ONSET_FRAMES
                        and track in self.static_shown):
                    labels[track] = copy.deepcopy(self.static_shown[track])
        indices = {'planner': native_task_index, 'online': native_task_index}
        for track in ('planner', 'online'):  # a remain static is shown once it has lasted MIN_STATIC frames
            static = recorded_static[track] and labels[track].get('simple') == STATIC
            self.static_run[track] = self.static_run[track] + 1 if static else 0
            if static and self.static_run[track] < MIN_STATIC and track in self.shown:
                indices[track], labels[track] = self.shown[track][0], copy.deepcopy(self.shown[track][1])
        native_task_index = indices['planner']
        planner = labels['planner']  # latched per planner subgoal, refreshed if a target moved
        key = (native_task_index, planner.get('simple'))
        if key != self.planner_key:
            self.planner_key, self.planner_first, self.planner_age = key, copy.deepcopy(planner), 0
        else:
            self.planner_age += 1
            if (self.planner_age % REFRESH_FRAMES == 0 and self.held_planner is None
                    and refreshable(planner, labels['online']) and target_moved(self.planner_first, planner)):
                self.planner_first = copy.deepcopy(planner)
            planner['targets'] = copy.deepcopy(self.planner_first.get('targets', []))
            planner['grounded'] = self.planner_first.get('grounded')
        self.last_planner = (native_task_index, copy.deepcopy(planner))
        for track in ('planner', 'online'):  # three forms: simple, grounded (front + wrist), grounded_front
            labels[track]['grounded_front'] = front_grounded(labels[track])
            if labels[track].get('simple') != STATIC:
                self.shown[track] = (indices[track], copy.deepcopy(labels[track]))
            else:
                self.static_shown[track] = copy.deepcopy(labels[track])
            self.previous_text[track] = labels[track].get('simple')
        return labels
