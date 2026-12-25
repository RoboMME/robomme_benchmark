"""StopCube study timing, using the same contact estimate as the training oracle."""

import numpy as np
import sapien

from robomme_plus.control.planner import ScrewPlanFailure


def wait_checkpoints(start, crossing, lead):
    """Native absolute steps: regular RoboMME's 100-step cadence, capped before contact."""
    final = max(start, round(crossing) - lead)
    return (*range(start + 100, final, 100), final)


def plan_button_motion(planner, point):
    pose = sapien.Pose(point, [0, 1, 0, 0])
    try:
        path = planner.move_to_pose_with_screw(pose, dry_run=True)
    except ScrewPlanFailure:
        path = -1
    if isinstance(path, int) and path == -1:
        path = planner.move_to_pose_with_RRTConnect(pose, dry_run=True)
    if not isinstance(path, dict) or path.get('status') != 'Success':
        raise RuntimeError('Cannot plan physical button motion')
    return path


def prepare_button(planner, point, *, fast):
    ready = point.copy()
    ready[2] = .11
    velocity, acceleration = planner.planner.joint_vel_limits, planner.planner.joint_acc_limits
    try:
        if fast:
            planner.planner.joint_vel_limits = np.full_like(velocity, 2.4)
            planner.planner.joint_acc_limits = np.full_like(acceleration, 2.4)
        path = plan_button_motion(planner, ready)
        if len(path['position']):
            planner.follow_path(path, refine_steps=2)
    finally:
        if fast:
            planner.planner.joint_vel_limits, planner.planner.joint_acc_limits = velocity, acceleration
    planner.close_gripper(t=6)


def contact_steps(planner, path, button_z):
    """Use forward kinematics plus the observed tracking delay, without executing motion."""
    model = planner.planner.pinocchio_model
    qpos = planner.robot.get_qpos().cpu().numpy()[0].copy()
    for index, joints in enumerate(path['position']):
        qpos[:len(joints)] = joints
        model.compute_forward_kinematics(qpos)
        local = model.get_link_pose(planner.planner.move_group_link_id)
        world = planner.base_pose * sapien.Pose(local[:3], local[3:])
        if world.p[2] <= button_z + .0225:
            return index + 2
    return len(path['position'])
