"""Replay RoboMME-Plus training episodes and write frame-aligned planner/online subgoal annotations.

Each H5 episode is replayed in the simulator. The demonstration uses the recorded oracle, and execution
replays the recorded joint actions. The replay re-renders segmentation (the H5 has none) to ground
each subgoal in the front and wrist cameras. The recorded frames are checked frame by frame (phase,
native step, RGB). The rules in ``robomme_plus.subgoals.rules`` are then applied to the whole episode.

Output per episode, ``<root>/episodes/<Task>-<k>/``:

- ``frames.json``: one entry per H5 timestep, with ``planner`` / ``online`` labels (``simple``,
  ``grounded``, ``grounded_front``, ``targets``; online adds ``target_states``) and ``timing``.
- ``raw_labels.json``: the replayed labels before the rules, so ``--reapply-rules`` needs no simulator.
- ``episode.json``: identity and replay checks. ``--video`` also writes ``views.mp4`` (front | wrist).

    python -m robomme_plus.subgoals.export --root out --h5 data/plus_train/h5 [--tasks BinFill --episodes 0]
    python -m robomme_plus.subgoals.validate --root out
    python -m robomme_plus.subgoals.publish --annotations out/episodes --h5-repo ... --lerobot-repo ...
"""

import argparse
import json
import shutil
import tempfile
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np

from robomme_plus import BenchmarkEnvBuilder
from robomme_plus.evaluation.grounding import CAMERAS, camera_segmentation, dual_grounding, frame_subgoals, press_target
from robomme_plus.evaluation.metadata import replay_identity
from robomme_plus.subgoals.move_cube import tool_subgoals
from robomme_plus.subgoals.rules import annotate_timing, front_grounded, motion, relabel_episode, speeds

SCHEMA = 'robomme-plus-dual/2'
RAW = 'raw_labels.json'
# Original H5 strings kept per frame (``source``); the grounded ones are the regular front-only form.
LEGACY = ('simple_subgoal', 'simple_subgoal_online', 'grounded_subgoal', 'grounded_subgoal_online')


def text(dataset):
    return dataset.asstr()[()].item() if dataset.shape == (1,) else dataset.asstr()[()]


def write_frames(path, task, rows, method=None, annotate=None):
    """Add the front-only form (and optional extra fields) to the final labels and write them."""
    for row in rows:
        for key in ('planner', 'online'):
            row[key]['grounded_front'] = front_grounded(row[key])
            if annotate is not None:
                row[key].update(annotate(task, row[key], method))
    annotate_timing(rows)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(rows, separators=(',', ':')))
    temp.replace(path)


def add_legacy(rows, episode):
    for row in rows:
        source = episode[f'timestep_{row["frame"]}/info']
        row['source'].update({key: text(source[key]) for key in LEGACY if key in source})


def save_raw(path, rows):
    path.write_text(json.dumps([{key: row[key] for key in ('planner', 'online')} for row in rows],
                               separators=(',', ':')))


def load_raw(path, rows):
    raw = json.loads(path.read_text())
    if len(raw) != len(rows):
        raise ValueError(f'{path}: {len(raw)} raw labels for {len(rows)} frames')
    for row, labels in zip(rows, raw):
        row.update(labels)


def apply_rules(task, rows, episode):
    """Planner clock, latched planner points, waits and lift-offs, from the recorded arm motion."""
    steps = [episode[f'timestep_{row["frame"]}/obs'] for row in rows]
    qpos = [step['joint_state'][()][:7] for step in steps]
    gripper = [np.ravel(step['gripper_state'][()]) for step in steps]
    height = [float(step['eef_state'][()][2]) for step in steps]
    relabel_episode(task, rows, motion(qpos, gripper), speeds(qpos, gripper), height)


def recorded_plan(native, raw, current, name, demo, cursor, previous):
    """Planner label for the recorded planner text: resolve its task entry in phase order and ground it."""
    same_run = previous == (demo, name)
    if previous is not None and previous[0] != demo:
        cursor = -1
    entries = [(index, entry) for index, entry in enumerate(native.task_list)
               if entry.get('name') == name and bool(entry.get('demonstration')) == demo]
    if not entries:
        if current['simple'] == name and not any(entry.get('name') == name for entry in native.task_list):
            return current, cursor
        return {'simple': name, 'grounded': name, 'targets': [], 'unresolved': True}, cursor
    for index, entry in entries:
        if index > cursor or (index == cursor and same_run):
            break
    else:
        return {'simple': name, 'grounded': name, 'targets': [], 'unresolved': True}, cursor
    active = getattr(native, '_annotation_planner_motion', None)
    if current['simple'] == name and index == (active[0] if active else getattr(native, 'current_task_index', None)):
        return current, index
    masks = {view: camera_segmentation(raw, sensor) for view, sensor in CAMERAS.items()}
    template = entry.get('dual_template', name + ' (target at <>)') if 'dual_segment' in entry else entry.get('subgoal_segment')
    segment = press_target(native, name, entry.get('dual_segment', entry.get('segment')))
    return dual_grounding(name, template, segment, masks, native.segmentation_id_map), index


def export(task, index, episode, output, write_video=False, annotate=None):
    """Replay one H5 episode and write its annotation files into ``output``."""
    builder = BenchmarkEnvBuilder(task, dataset='train', action_space='joint_angle')
    metadata = builder.get_episode_metadata(index)
    recorded = json.loads(text(episode['setup/episode_metadata']))
    if (replay_identity(task, recorded) != replay_identity(task, metadata)
            or recorded.get('perceptual_variation') != metadata.get('perceptual_variation')):
        raise ValueError('Training metadata and H5 do not match')
    count, demos = (int(episode.attrs[key]) for key in ('frames', 'demonstration_frames'))
    fps = int(episode['setup/control_freq'][()])
    if fps != metadata['control_freq']:
        raise ValueError('Training control rate mismatch')
    rows, cursor = [], -1
    env = builder.make_env_for_episode(index)
    demo_wrapper = env.get_wrapper_attr('get_demonstration_trajectory').__self__
    env.get_wrapper_attr('limit_reset_attempts')(1)
    native = env.unwrapped
    original = demo_wrapper.env.step
    executing = False
    writer = None

    def capture_frame(demo):
        nonlocal cursor
        number = len(rows)
        if number >= count:
            raise ValueError('Replay longer than H5')
        step = episode[f'timestep_{number}']
        source = step['info']
        tick = int(native.elapsed_steps.item())
        if demo != bool(source['is_video_demo'][()]) or tick != int(source['native_control_step'][()]):
            raise ValueError(f'Frame {number}: phase/native tick ({demo}, {tick}) differs from H5 '
                             f'({bool(source["is_video_demo"][()])}, {source["native_control_step"][()]})')
        raw = native.get_obs(info={})
        tracks = frame_subgoals(native, raw)
        names = {key: text(source[key]) for key in LEGACY if key in source}
        previous = (rows[-1]['demo'], rows[-1]['source']['simple_subgoal']) if rows else None
        tracks['planner'], cursor = recorded_plan(native, raw, tracks['planner'], names['simple_subgoal'], demo, cursor, previous)
        tracks = tool_subgoals(native, raw, tracks)  # MoveCube: tool-use subgoals instead of the generic one
        views, mae = [], {}
        for view, sensor in CAMERAS.items():
            rgb = raw['sensor_data'][sensor]['rgb'][0].cpu().numpy()
            views.append(rgb)
            mae[view] = round(float(np.abs(rgb.astype(np.int16) - step[f'obs/{view}_rgb'][()]).mean()), 3)
        if writer is not None:
            writer.append_data(np.concatenate(views, axis=1))
        rows.append(dict(frame=number, native_step=tick, demo=demo, **tracks, source=names, rgb_mae=mae))

    def capture(action):
        if executing or (native.demonstration_record_traj and native.current_task_demonstration
                         and native.current_task_name != 'NO RECORD'):
            capture_frame(not executing)
        return original(action)

    demo_wrapper.env.step = capture
    original_reset = demo_wrapper.env.reset

    def reset_with_recorded_peg_demo(**kwargs):  # InsertPeg: replay the recorded demonstration controls
        result = original_reset(**kwargs)
        for entry in native.task_list:
            if entry.get('demonstration') and entry['name'] != 'NO RECORD':
                def replay_segment(wrapped, planner, name=entry['name']):
                    while len(rows) < demos:
                        step = episode[f'timestep_{len(rows)}']
                        if text(step['info/simple_subgoal']) != name:
                            break
                        before = len(rows)
                        wrapped.step(step['action/native_joint_action'][()])
                        if len(rows) == before:
                            raise ValueError('Recorded peg demonstration did not advance')
                entry['solve'] = replay_segment
        return result

    if task == 'InsertPeg':
        demo_wrapper.env.reset = reset_with_recorded_peg_demo
    try:
        if write_video:
            import imageio.v2 as imageio
            video = imageio.get_writer(output/'views.mp4', fps=fps, codec='libx264', quality=8,
                                       ffmpeg_params=['-threads', '1', '-movflags', '+faststart'])
        else:
            video = nullcontext()
        with video as writer:
            if task == 'MoveCube':  # replay the recorded controls of both phases
                native.use_demonstrationwrapper = False
                native.reset(seed=metadata['seed'])
                for number in range(count):
                    if number == demos:
                        native.evaluate(solve_complete_eval=True)
                        native._switch_to_execution(native, None)
                        native.evaluate(solve_complete_eval=True)
                    capture_frame(number < demos)
                    native.step(episode[f'timestep_{number}/action/native_joint_action'][()])
                info = {'status': 'success' if native.result()['success'] else 'fail'}
            else:
                _, info = env.reset()
                if len(rows) != demos:
                    raise ValueError(f'Replayed {len(rows)} of {demos} demonstration frames')
                executing = True
                for number in range(demos, count):
                    _, _, terminated, truncated, info = env.step(episode[f'timestep_{number}/action/joint_action'][()])
                    if info.get('action_error'):
                        raise RuntimeError(info.get('error_message'))
                    if terminated or truncated:
                        break
            if len(rows) != count or info.get('status') != 'success':
                raise ValueError(f'Incomplete execution: {len(rows)}/{count}, {info.get("status")}')
    finally:
        demo_wrapper.env.step = original
        demo_wrapper.env.reset = original_reset
        env.close()
    header = dict(schema=SCHEMA, online_grounding='dynamic-visible-unheld',
                  task=task, episode=index, seed=metadata['seed'],
                  goal=text(episode['setup/task_goal']), fps=fps, frames=count, demo_frames=demos,
                  width=int(episode['timestep_0/obs/front_rgb'].shape[1]), height=int(episode['timestep_0/obs/front_rgb'].shape[0]),
                  unresolved_planner_frames=sum(bool(row['planner'].get('unresolved')) for row in rows),
                  mean_rgb_mae={view: round(sum(row['rgb_mae'][view] for row in rows)/count, 3) for view in CAMERAS})
    save_raw(output/RAW, rows)
    apply_rules(task, rows, episode)
    write_frames(output/'frames.json', task, rows, metadata.get('variant'), annotate)
    (output/'episode.json').write_text(json.dumps(header, indent=2))


def reapply_rules(task, episode, target, annotate=None):
    """Re-apply the rules to an exported episode from its saved replay labels (no simulator)."""
    path = target/'frames.json'
    metadata = json.loads(text(episode['setup/episode_metadata']))
    rows = json.loads(path.read_text())
    load_raw(target/RAW, rows)
    add_legacy(rows, episode)
    apply_rules(task, rows, episode)
    write_frames(path, task, rows, metadata.get('variant'), annotate)


def replay_again(task, index, episode, target, root, annotate=None, check=None):
    """Replay an exported episode again and replace its annotation files (an existing video is kept)."""
    from robomme_plus.subgoals.validate import audit

    before = json.loads((target/'frames.json').read_text())
    with tempfile.TemporaryDirectory(dir=root) as temp:
        stage = Path(temp)
        if (target/'views.mp4').exists():
            (stage/'views.mp4').hardlink_to(target/'views.mp4')
        export(task, index, episode, stage, write_video=False, annotate=annotate)
        after = json.loads((stage/'frames.json').read_text())
        if len(before) != len(after) or any(old[key] != new[key] for old, new in zip(before, after)
                                            for key in ('frame', 'native_step', 'demo')):
            raise ValueError('The new replay does not match the exported frames')
        counts = audit(stage, check)
        if counts['unresolved'] or counts['nonzero_rgb_mae']:
            raise ValueError('The new replay did not exactly reproduce the recorded frames')
        backup = root/'previous'/target.name
        backup.mkdir(parents=True, exist_ok=True)
        for name in ('frames.json', 'episode.json', RAW):
            if (target/name).exists():
                shutil.copy2(target/name, backup/name)
            (stage/name).replace(target/name)


def main(argv=None, annotate=None, check=None):
    """CLI. ``annotate(task, label, method) -> dict`` adds fields to each label; ``check`` extends the audit."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True, help='Output folder (episodes/ is created inside)')
    parser.add_argument('--h5', type=Path, required=True, help='Folder with record_dataset_<Task>.h5')
    parser.add_argument('--tasks', nargs='+', choices=BenchmarkEnvBuilder.get_task_list(), default=BenchmarkEnvBuilder.get_task_list())
    parser.add_argument('--episodes', nargs='+', type=int)
    parser.add_argument('--video', action='store_true', help='Also write views.mp4 (front | wrist) per episode')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--reapply-rules', '--refresh-actions', dest='reapply', action='store_true',
                      help='Re-apply the rules to exported episodes from raw_labels.json (no simulator)')
    mode.add_argument('--replay-again', '--refresh-grounding', dest='replay', action='store_true',
                      help='Replay exported episodes again and replace their annotation files')
    args = parser.parse_args(argv)
    base = args.root/'episodes'
    base.mkdir(parents=True, exist_ok=True)
    errors = []
    for task in args.tasks:
        with h5py.File(args.h5/f'record_dataset_{task}.h5', 'r') as dataset:
            indices = sorted(int(key.split('_')[1]) for key in dataset if key.startswith('episode_'))
            for index in indices if args.episodes is None else args.episodes:
                target, episode = base/f'{task}-{index}', dataset[f'episode_{index}']
                try:
                    if (target/'episode.json').exists():
                        if args.reapply:
                            reapply_rules(task, episode, target, annotate)
                        elif args.replay:
                            replay_again(task, index, episode, target, args.root, annotate, check)
                            print('Replayed', target, flush=True)
                        continue
                    if args.reapply or args.replay:
                        continue
                    with tempfile.TemporaryDirectory(dir=args.root) as temp:
                        stage = Path(temp)/'stage'
                        stage.mkdir()
                        export(task, index, episode, stage, write_video=args.video, annotate=annotate)
                        stage.rename(target)
                    print('Exported', target, flush=True)
                except Exception as exc:
                    errors.append(f'{task}-{index}: {type(exc).__name__}: {exc}')
                    print(errors[-1], flush=True)
    return int(bool(errors))


if __name__ == '__main__':
    raise SystemExit(main())
