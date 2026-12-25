"""Motion for participant-selected actors in the training simulator."""

import numpy as np
import sapien

from robomme_plus.common.sim import position, scalar, step_number
from robomme_plus.control.reset import get_reset_panda_param


def preserve_gripper(native, planner):
    if hasattr(planner, 'gripper_state'):
        controller = native.agent.controller.controllers['gripper']
        target = float(native.agent.robot.get_drive_targets()[0, -1].item())
        if controller.config.normalize_action:
            lower, upper = controller.config.lower, controller.config.upper
            target = float(np.clip(2 * (target - lower) / (upper - lower) - 1, -1, 1))
        planner.gripper_state = target


def return_home(native, planner):
    """Move only the arm through physics, never reset the robot, task, or gripper."""
    current = native.agent.robot.get_qpos()[0].cpu().numpy().copy()
    preserve_gripper(native, planner)
    home = get_reset_panda_param('qpos')[:7]
    if np.max(np.abs(current[:7] - home)) < .01:
        path = {'position': home[None, :], 'velocity': np.zeros((1, 7))}
    else:
        path = planner.planner.plan_qpos_to_qpos([home], current, time_step=native.control_timestep)
        if path['status'] != 'Success' or not len(path['position']):
            raise RuntimeError('Could not plan a path home')
    return planner.follow_path(path, refine_steps=4)


def plan(planner, goal):
    """A path to ``goal``: the straight (screw) path first, then RRT-Connect, as the oracle retries."""
    try:
        path = planner.move_to_pose_with_screw(goal, dry_run=True)
    except RuntimeError:  # ScrewPlanFailure from the fail-aware planner
        path = -1
    if isinstance(path, dict) and path.get('status') == 'Success':
        return path
    rrt = getattr(planner, 'move_to_pose_with_RRTConnect', None)
    if rrt is not None:
        for _ in range(2):
            try:
                path = rrt(goal, dry_run=True)
            except RuntimeError:
                continue
            if isinstance(path, dict) and path.get('status') == 'Success':
                return path
    return None


def follow_live_pose(planner, read_pose, *, max_steps=240, tcp=None, reach=.01):
    """Follow the same actor during approach, replanning when it moves, until the gripper is there.

    ``tcp()`` gives the gripper pose; when the gripper is within ``reach`` of a moving goal the
    approach counts as done even though the goal moved during the last segment."""
    spent = 0
    while spent < max_steps:
        goal = read_pose()
        path = plan(planner, goal)
        if path is None:
            raise RuntimeError('Could not reach the selected object')
        length = len(path['position'])
        for start in range(0, length, 6):
            end = min(start + 6, length, start + max_steps - spent)
            if end <= start:
                break
            planner.follow_path({key: path[key][start:end] for key in ('position', 'velocity')})
            spent += end - start
            current = read_pose()
            if tcp is not None and np.linalg.norm(tcp().p - current.p) < reach \
                    and abs(np.dot(tcp().q, current.q)) > np.cos(np.deg2rad(5)):
                return
            moved = np.linalg.norm(current.p - goal.p) > .004
            rotated = abs(np.dot(current.q, goal.q)) < np.cos(np.deg2rad(3))
            if moved or rotated or end < min(start + 6, length):
                break
        else:
            return
    raise RuntimeError('Tracking timed out before reaching the selected object')


def predictor(native, actor):
    """Where a moving object the task itself moves will be at a future step, or None.

    PickXtimes' moving placement ring follows the controller's ellipse; BinFill's conveyor cubes
    ride the belt at a constant speed. Other objects are treated as still."""
    from robomme_plus.tasks.counting.utils.controllers import ConveyorCounting, MovingPlacement
    controller = getattr(native, '_counting', None)
    now = int(step_number(native))
    if isinstance(controller, MovingPlacement) and actor is getattr(native, 'target', None):
        return controller.target_position
    if isinstance(controller, ConveyorCounting) and not scalar(native.agent.is_grasping(actor)):
        return Belt(native, actor, controller.config['belt_speed_m_s'] * native.control_timestep)
    return None


class Belt:
    """A conveyor cube's future position: its current position plus the measured belt rate.

    The rate starts from the configured belt speed and is re-measured from the cube's own motion
    while the arm moves (``observe``), so the final descent aims where the cube really goes."""

    def __init__(self, native, actor, rate):
        self.native, self.actor, self.rate = native, actor, rate
        self.mark = None

    def __call__(self, step):
        point = position(self.actor, initial=False).copy()
        point[1] += (step - int(step_number(self.native))) * self.rate
        return point

    def start(self):
        self.mark = (float(position(self.actor, initial=False)[1]), int(step_number(self.native)))

    def observe(self, waypoints):
        if self.mark is not None and waypoints > 0:
            moved = float(position(self.actor, initial=False)[1]) - self.mark[0]
            self.rate = moved / waypoints


def intercept(native, planner, predict, height, orientation, lead_steps=0):
    """Go to where a moving object will be when the arm arrives (as the oracle intercepts)."""
    now = int(step_number(native))
    duration, path = 20, None
    for _ in range(12):
        point = np.asarray(predict(now + duration + lead_steps), dtype=float).copy()
        point[2] = height
        path = plan(planner, sapien.Pose(point, orientation))
        if path is None:
            raise RuntimeError('Could not reach the selected object')
        if abs(len(path['position']) - duration) <= 1:
            break
        duration = len(path['position'])
    if hasattr(predict, 'start'):
        predict.start()
    planner.follow_path(path)
    if hasattr(predict, 'observe'):
        predict.observe(len(path['position']))


def translated_pose(actor, orientation, *, height=None, dz=0.):
    point = position(actor, initial=False).copy()
    point[2] = point[2] + dz if height is None else height
    return sapien.Pose(point, orientation)


def tracked_pick(native, planner, actor, *, cover=False):
    from robomme_plus.control.planning import compute_grasp_info_by_obb, get_actor_obb

    height = .2 if cover else .15
    for _ in range(2):
        planner.open_gripper()
        down = np.array([0., 0., -1.])
        closing = native.agent.tcp.pose.sp.to_transformation_matrix()[:3, 1]
        axis = compute_grasp_info_by_obb(get_actor_obb(actor), approaching=down, target_closing=closing)['closing']
        local_axis = actor.pose.sp.to_transformation_matrix()[:3, :3].T @ axis

        def grasp(height=None):
            axis = actor.pose.sp.to_transformation_matrix()[:3, :3] @ local_axis
            axis[2] = 0.
            axis /= max(np.linalg.norm(axis), 1e-8)
            orientation = native.agent.build_grasp_pose(down, axis, position(actor, False)).q
            return translated_pose(actor, orientation, height=height, dz=.01 if cover else 0.)

        gripper = lambda: native.agent.tcp.pose.sp
        moving = predictor(native, actor)
        if moving is not None:  # a cube on the conveyor: meet it where it will be, close as it arrives
            orientation = grasp().q
            intercept(native, planner, moving, height, orientation)
            intercept(native, planner, moving, float(position(actor, False)[2]) + (.01 if cover else 0.), orientation,
                      lead_steps=3)
            planner.close_gripper(t=6)
        else:
            follow_live_pose(planner, lambda: grasp(height), tcp=gripper, max_steps=400)
            follow_live_pose(planner, grasp, tcp=gripper, max_steps=400, reach=.006)
            planner.close_gripper()
        if scalar(native.agent.is_grasping(actor)):
            lift = translated_pose(actor, native.agent.tcp.pose.sp.q, height=height)
            planner.move_to_pose_with_screw(lift)
            if scalar(native.agent.is_grasping(actor)):
                return
    planner.open_gripper()
    raise RuntimeError('The gripper did not retain the selected object')


def tracked_destination(native, planner, actor, choice):
    orientation = native.agent.tcp.pose.sp.q

    def approach(height):
        follow_live_pose(planner, lambda: translated_pose(actor, orientation, height=height),
                         tcp=lambda: native.agent.tcp.pose.sp, max_steps=400)

    if choice == 'swing':
        return approach(.1)
    moving = predictor(native, actor) if choice == 'place' else None
    if choice == 'bin':
        approach(.2)
    elif moving is not None:  # a moving ring: be there when it arrives, then lower with it
        intercept(native, planner, moving, .16, orientation)
        intercept(native, planner, moving, .04, orientation, lead_steps=4)
    else:
        approach(.15)
        approach(None)
    planner.open_gripper()
    here = position(native.agent.tcp, False).copy()
    candidates = []
    if choice == 'bin':
        candidates.append(here + [-.1, 0., 0.])
    candidates.append(here.copy())
    for retreat in candidates:  # back off (or just up); the drop already happened, so never fail here
        retreat[2] = .2 if choice == 'bin' else .15
        path = plan(planner, sapien.Pose(retreat, orientation))
        if path is not None:
            return planner.follow_path(path)
    return None
