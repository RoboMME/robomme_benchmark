"""Training-only, human-directed oracle primitives."""

from gymnasium.spaces import Space
from gymnasium import Wrapper

from robomme_plus.common.sim import position, step_number
from robomme_plus.control import study_motion
from robomme_plus.control.choices import DEFAULT_WAIT_STEPS, MENUS, NO_POINT, candidates_for, execute_choice, match_clicks, parse_choice
from robomme_plus.control.waypoint import MultiStepDemonstrationWrapper
from robomme_plus.evaluation.batches import _collect_dense_steps, flatten_info, to_step_batch


class ChoiceSpace(Space):
    def __init__(self, task):
        super().__init__()
        self.task = task

    def contains(self, action):
        try:
            parse_choice(self.task, action)
            return True
        except ValueError:
            return False

    def sample(self, mask=None):
        choice = str(self.np_random.choice(list(MENUS[self.task])))
        return {'choice': choice, 'points': {} if choice in NO_POINT else
                {'front': self.np_random.integers(256, size=2).tolist()}}


class SubgoalChoiceWrapper(MultiStepDemonstrationWrapper):
    def __init__(self, env):
        super().__init__(env)
        self.task = env.unwrapped.task_name
        self.action_space = ChoiceSpace(self.task)
        env.unwrapped._enable_study_choices = True

    def _get_planner(self):
        previous = self._planner
        if self.task == 'MoveCube':
            from robomme_plus.tasks.imitation.move_cube_support.reference import planner_for
            trial = self.unwrapped._execution_trial
            if previous is None or getattr(self, '_planner_trial', None) != trial:
                self._planner = planner_for(self.env)
                self._planner_trial = trial
            return self._planner
        planner = super()._get_planner()
        if previous is not planner and self.task == 'BinFill':
            study_motion.conveyor_pace(self.unwrapped, planner)
        if previous is not planner and self.task in ('PatternLock', 'RouteStick'):
            import sapien
            from transforms3d.quaternions import mat2quat
            from robomme_plus.tasks.imitation.utils.split_stick import lowered
            native = self.unwrapped
            config = native._imitation_config
            fraction = config['execution_stick_fraction']
            tilt = config.get('execution_stick_tilt_deg') if self.task == 'PatternLock' else None
            transform = planner._transform_pose_for_planning
            vertical = mat2quat(native._trace_start_pose[1])
            planner._transform_pose_for_planning = lambda pose: transform(lowered(
                pose if tilt is None else sapien.Pose(pose.p, vertical), fraction, tilt))
        return planner

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        if self.task == 'StopCube':
            self._stop_descent = None
            self._set_wait_checkpoints(self.unwrapped.interval)
        return obs, dict(info, available_multi_choices=dict(MENUS[self.task]))

    def _set_wait_checkpoints(self, lead):
        from robomme_plus.control.stop_button import wait_checkpoints
        native = self.unwrapped
        controller = native._counting
        crossing = controller.start + controller.route.crossing_step(native.stop_time)
        self._wait_checkpoints = wait_checkpoints(controller.start, crossing, lead)

    def _stop_button_action(self, choice, planner, actor):
        from robomme_plus.control.stop_button import contact_steps, plan_button_motion, prepare_button
        from robomme_plus.tasks.counting.utils.variations import FAST_STOP_SPEEDS
        native = self.unwrapped
        if choice == 'prepare':
            point = position(actor, initial=False).copy()
            self._stop_descent = None
            prepare_button(planner, point, fast=native._counting.config['speed'] in FAST_STOP_SPEEDS)
            path = plan_button_motion(planner, point)
            self._set_wait_checkpoints(contact_steps(planner, path, point[2]))
            self._stop_descent = path
        else:
            path = self._stop_descent
            self._stop_descent = None
            if path is None:
                planner.close_gripper()
                path = plan_button_motion(planner, position(native.button, initial=False))
            planner.follow_path(path, refine_steps=6)

    def study_target_lock(self, action):
        choice, points = parse_choice(self.task, action)
        native = self.unwrapped
        if not points:  # commands without a click (put down, wait, home) have no target
            return None
        from robomme_plus.control.choices import hidden_points
        candidates = candidates_for(native, choice)
        frame = self.env.study_camera_frame
        return match_clicks(points, frame, native.segmentation_id_map, candidates,
                            hidden_points(native, frame, candidates, choice))

    def step(self, action):
        lock = self.study_target_lock(action)
        choice = action['choice']
        steps = action.get('steps', DEFAULT_WAIT_STEPS)
        if self.task == 'StopCube':
            if choice == 'wait':
                now = step_number(self.unwrapped)
                steps = next((target - now for target in self._wait_checkpoints if target > now), 0)
                if steps == 0:
                    obs, info = self.env.observe_current()
                    return obs, 0., False, False, dict(info, available_multi_choices=dict(MENUS[self.task]),
                                                       message='No remaining wait checkpoints; time did not advance.')
            elif choice == 'home':
                self._stop_descent = None
                self._set_wait_checkpoints(self.unwrapped.interval)
        planner = self._get_planner()
        actor = lock.actor if lock else None
        if self.task == 'StopCube' and choice in ('prepare', 'stop'):
            dense = _collect_dense_steps(planner, lambda: self._stop_button_action(choice, planner, actor))
        else:
            dense = _collect_dense_steps(planner, lambda: execute_choice(self.env, planner, choice, actor, steps=steps))
        if dense == -1 or not dense:
            raise RuntimeError('The selected primitive produced no motion')
        obs, rewards, terminated, truncated, infos = to_step_batch(dense)
        info = flatten_info(infos)
        info['available_multi_choices'] = dict(MENUS[self.task])
        return obs, rewards[-1], terminated[-1], truncated[-1], info


class StudyInfoWrapper(Wrapper):
    """Apply the participant boundary outside error recovery and retries, too."""

    def _public(self, info):
        allowed = ('task_goal', 'status', 'error_message', 'action_error', 'execution_control_steps',
                   'remaining_steps', 'trial_reset', 'trial_index', 'message', 'failure_reason',
                   'dual_subgoals', 'dual_subgoals_list', 'dual_subgoals_raw')
        result = {key: info[key] for key in allowed if key in info}
        if result.get('action_error'):
            message = result.get('error_message', '')
            if not message.startswith(('Select ', 'Front and wrist clicks', 'Point outside', 'This choice', 'First ',
                                       'The selected method is not present', 'Tracking timed out',
                                       'Could not reach the selected', 'The gripper did not retain')):
                result['error_message'] = 'The planner could not execute that command.'
        result['available_multi_choices'] = dict(MENUS[self.unwrapped.task_name])
        return result

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return obs, self._public(info)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return obs, reward, terminated, truncated, self._public(info)
