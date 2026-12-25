import numpy as np
import pytest

from robomme_plus import BenchmarkEnvBuilder
from robomme_plus.evaluation.grounding import actor_point, camera_segmentation


@pytest.mark.dataset
def test_wrong_human_pick_executes_on_the_distractor_and_does_not_reveal_the_answer():
    env = BenchmarkEnvBuilder('PickXtimes', dataset='train', action_space='multi_choice').make_env_for_episode(0)
    try:
        _, info = env.reset()
        assert 'dual_subgoals' not in info and 'simple_subgoal_online' not in info
        native = env.unwrapped
        mask = camera_segmentation(env.get_wrapper_attr('study_camera_frame'), 'base_camera')
        point = next(center for actor in native.non_target_cubes
                     if (center := actor_point(actor, mask, native.segmentation_id_map)) is not None)
        obs, _, terminated, _, info = env.step({'choice': 'pick', 'points': {'front': point}})
        assert len(obs['front_rgb_list']) > 1
        assert bool(terminated) and info['status'] == 'fail'
        assert 'available_multi_choices' in info and 'grounded_subgoal_online' not in info
    finally:
        env.close()


@pytest.mark.dataset
def test_homing_after_pick_keeps_cube_and_wait_advances_only_requested_frames():
    from robomme_plus.common.sim import scalar
    from robomme_plus.control.reset import get_reset_panda_param

    env = BenchmarkEnvBuilder('PickXtimes', dataset='train', action_space='multi_choice').make_env_for_episode(0)
    try:
        env.reset()
        native = env.unwrapped
        _, _, _, _, picked = env.step({'choice': 'pick', 'points': {'wrist': [110, 127]}})
        assert not picked.get('action_error') and scalar(native.agent.is_grasping(native.target_cube))
        grip = native.agent.robot.get_drive_targets()[0, -1].item()
        obs, _, _, _, info = env.step({'choice': 'home'})
        assert not info.get('action_error') and len(obs['wrist_rgb_list']) > 1
        assert scalar(native.agent.is_grasping(native.target_cube))
        joints = native.agent.robot.get_qpos()[0, :7].cpu().numpy()
        assert np.allclose(joints, get_reset_panda_param('qpos')[:7], atol=.06)
        for action, duration in (({'choice': 'wait'}, 16), ({'choice': 'wait', 'steps': 32}, 32)):
            last_step = info['execution_control_steps']
            obs, _, _, _, info = env.step(action)
            assert not info.get('action_error') and len(obs['front_rgb_list']) == duration
            assert info['execution_control_steps'] == last_step + duration
            assert native.agent.robot.get_drive_targets()[0, -1].item() == pytest.approx(grip)
    finally:
        env.close()


@pytest.mark.dataset
@pytest.mark.parametrize('episode', [0, 1, 2])
def test_stopcube_checkpoint_wait_then_human_press(episode):
    from robomme_plus.control.choices import candidates_for
    from robomme_plus.evaluation.grounding import CAMERAS

    env = BenchmarkEnvBuilder('StopCube', dataset='train', action_space='multi_choice').make_env_for_episode(episode)
    try:
        env.reset()
        native = env.unwrapped

        def target_action(choice):
            raw = env.get_wrapper_attr('study_camera_frame')
            for view, sensor in CAMERAS.items():
                for part, _ in candidates_for(native, choice):
                    point = actor_point(part, camera_segmentation(raw, sensor), native.segmentation_id_map)
                    if point is not None:
                        return {'choice': choice, 'points': {view: point}}
            pytest.fail(f'No visible {choice} target')

        _, _, _, _, info = env.step(target_action('prepare'))
        assert not info.get('action_error')
        clock = int(native.elapsed_steps.item())
        checkpoints = env.get_wrapper_attr('_wait_checkpoints')
        assert checkpoints[-1] > clock
        for target in checkpoints:
            if target <= clock:
                continue
            obs, _, terminated, truncated, info = env.step({'choice': 'wait'})
            assert not (terminated or truncated or info.get('action_error'))
            assert int(native.elapsed_steps.item()) == target
            assert len(obs['front_rgb_list']) == target - clock
            clock = target
        _, _, _, _, info = env.step({'choice': 'wait'})
        assert not info.get('action_error') and int(native.elapsed_steps.item()) == clock
        assert not native.stop
        _, _, terminated, _, info = env.step(target_action('stop'))
        assert terminated and info['status'] == 'success'
    finally:
        env.close()
