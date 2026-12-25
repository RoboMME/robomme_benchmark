"""One participant episode. Runs inside a simulator worker process.

Everything returned here is shown to the participant: the goal, the two current camera
images, one look-back timeline (the demonstration, then every executed action), and the
participant's own commands. Episode metadata and ground-truth points never leave this
module. Practice rounds on the training split may also carry a *hint* derived from the
training-only oracle subgoal; held-out rounds never do (the builder refuses oracle
annotations outside the training split).
"""

import base64
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from robomme_plus.control.choices import DEFAULT_WAIT_STEPS, MENUS, NO_POINT, WAIT_STEPS

from .tasks import action_menu, display_label


def _rgb(value):
    import numpy as np
    return np.asarray(value.cpu() if hasattr(value, 'cpu') else value, dtype=np.uint8)


def _time(info):
    remaining, used = info.get('remaining_steps'), info.get('execution_control_steps', 0)
    if remaining is None:
        return None
    return dict(remaining=int(remaining), limit=int(remaining) + int(used) if remaining else max(int(used), 1))


def _box(mask, pad=3):
    import numpy as np
    rows, cols = np.nonzero(mask)
    if not len(rows):
        return None
    height, width = mask.shape
    return [max(0, int(rows.min()) - pad), max(0, int(cols.min()) - pad),
            min(height - 1, int(rows.max()) + pad), min(width - 1, int(cols.max()) + pad)]


class EpisodeRunner:
    def __init__(self, task, split, episode, folder, media_prefix, builder=None, hints=False, demo_replay=True):
        if task not in MENUS:
            raise ValueError('Unsupported study task')
        if hints and split != 'train':
            raise ValueError('Hints are only available in practice rounds')
        self.task, self.split, self.episode = task, split, episode
        self.folder, self.media_prefix = Path(folder), media_prefix
        self.builder, self.hints, self.demo_replay = builder, hints, demo_replay
        self.env = None
        self.turn, self.done, self.history, self.latest = 0, False, [], None
        self.segments = []  # look-back timeline pieces: demonstration, then one per action with motion

    def start(self):
        if self.builder is None:
            from robomme_plus import BenchmarkEnvBuilder
            self.builder = BenchmarkEnvBuilder
        self.folder.mkdir(parents=True, exist_ok=False)
        builder = self.builder(self.task, dataset=self.split, action_space='multi_choice')
        self.method = builder.episode_variant(self.episode) if self.hints else None
        options = {'include_dual_subgoals': True} if self.hints else {}
        self.env = builder.make_env_for_episode(self.episode, **options)
        try:
            obs, info = self.env.reset()
            self.fps = int(getattr(self.env.unwrapped, 'control_freq', 20))
            return self._result(obs, info, {'event': 'reset', 'task': self.task, 'split': self.split, 'episode': self.episode})
        except Exception:
            self.close()
            raise

    def _check(self, turn):
        if self.env is None or type(turn) is not int or turn != self.turn:
            raise ValueError('This page is out of date. Reload to continue; nothing was executed.')
        if self.done:
            raise ValueError('This round has already ended')

    def _lock(self, action):
        return self.env.get_wrapper_attr('study_target_lock')(action)

    def preview(self, turn, action):
        import cv2
        self._check(turn)
        lock = self._lock(action)
        views = {}
        if lock:
            for view, mask in lock.masks.items():
                contours, _ = cv2.findContours(mask.astype('uint8'), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                views[view] = dict(point=lock.matched_points[view],
                                   outlines=[contour.reshape(-1, 2).tolist() for contour in contours])
        return {'views': views}

    def step(self, turn, action):
        self._check(turn)
        if self.task == 'StopCube' and isinstance(action, dict):
            action = {key: value for key, value in action.items() if key != 'steps'}
        lock = self._lock(action)  # rejects bad clicks before any physics
        selection = {'matched_points': lock.matched_points, 'segment_ids': lock.segment_ids} if lock else None
        hint = (self.latest or {}).get('hint')
        obs, _, terminated, truncated, info = self.env.step(action)
        self.turn += 1
        self.done = bool(terminated) or bool(truncated)
        followed = None if not hint or not hint.get('choice') else hint['choice'] == action.get('choice')
        return self._result(obs, info, {'event': 'step', 'action': action, 'decision_turn': self.turn - 1,
                                        'selection': selection, 'followed_hint': followed})

    def resume(self):
        if self.latest is None:
            raise ValueError('No active round')
        return self.latest

    def _media(self, name):
        return f'{self.media_prefix}/{name}'

    def _write_clip(self, obs, name):
        import imageio.v2 as imageio
        import numpy as np
        with imageio.get_writer(self.folder/name, fps=self.fps, codec='libx264', quality=8, macro_block_size=16,
                                ffmpeg_params=['-threads', '1', '-movflags', '+faststart']) as writer:
            for front, wrist in zip(obs['front_rgb_list'], obs['wrist_rgb_list'], strict=True):
                writer.append_data(np.concatenate((_rgb(front), _rgb(wrist)), axis=1))

    def _timeline(self):
        """Join the look-back pieces losslessly into one video, so the page scrubs a single file."""
        import imageio_ffmpeg
        pieces = [piece for piece in self.segments if piece['kind'] == 'action' or self.demo_replay or self.turn == 0]
        if not pieces:
            return None
        name = f'timeline-{self.turn}.mp4'
        listing = self.folder/'timeline.txt'
        listing.write_text(''.join(f"file '{piece['file']}'\n" for piece in pieces))
        partial = self.folder/f'timeline-{self.turn}.part'
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), '-v', 'error', '-y', '-f', 'concat', '-safe', '0',
                        '-i', str(listing), '-c', 'copy', '-movflags', '+faststart', '-f', 'mp4', str(partial)],
                       check=True, cwd=self.folder)
        partial.replace(self.folder/name)
        built = sorted(self.folder.glob('timeline-*.mp4'), key=lambda path: int(path.stem.split('-')[1]))
        for stale in built[:-2]:  # keep the previous one for a page that is still loading it
            stale.unlink()
        start, layout = 0, []
        for piece in pieces:
            layout.append(dict(kind=piece['kind'], turn=piece['turn'], start=start, frames=piece['frames']))
            start += piece['frames']
        return dict(url=self._media(name), frames=start, fps=self.fps, segments=layout)

    def _hint(self, info):
        """Next-subgoal hint for practice: which action, which object (box), and a short message."""
        from robomme_plus.control.choices import action_from_subgoal
        # The raw online subgoal of the current frame: the labeling rules (fixed planner points, waits,
        # lift-offs) describe recordings and must not steer the next action.
        label = (info.get('dual_subgoals_raw') or info.get('dual_subgoals') or {}).get('online')
        if self.done or not isinstance(label, dict):
            return None
        simple = str(label.get('simple') or '').strip()
        if not simple or simple.upper() == 'NO RECORD':
            return None
        action = action_from_subgoal(self.task, label, demonstrated_method=self.method)
        states = label.get('target_states', [])
        holding = 'held' in states
        if self.task == 'StopCube' and action and action['choice'] in ('wait', 'stop'):
            action, simple = self._stopcube_hint()
        if (self.task == 'BinFill' and action is None and simple.lower().startswith('pick up')
                and not holding and label.get('targets') and not any(any(target.values()) for target in label['targets'])):
            action, simple = {'choice': 'wait', 'points': {}}, MENUS[self.task]['wait']  # the cube has not arrived
        if action is None and label.get('targets') and not holding:
            action = self._covered_target(label)  # the target is behind the arm: point where it is
        hint = dict(subgoal=display_label(simple), choice=None, boxes={})
        if action is None:
            if holding and 'not_visible' not in states:
                hint['text'] = f'Next: {display_label(simple)}. The robot is already holding the object; no object click is needed.'
                return hint
            hint['text'] = f'Next: {display_label(simple)}.' + (
                ' The target is out of view; try “Back to home position”.' if label.get('targets') else '')
            return hint
        hint['choice'] = action['choice']
        menu = display_label(MENUS[self.task][action['choice']])
        points = {view: point for view, point in action.get('points', {}).items() if point is not None}
        if points:
            try:
                lock = self._lock(action)
                hint['boxes'] = {view: box for view, mask in (lock.masks if lock else {}).items()
                                 if (box := _box(mask)) is not None}
            except ValueError:
                pass
            for view, (row, col) in points.items():  # fall back to a box around the annotated point
                hint['boxes'].setdefault(view, [max(0, row - 10), max(0, col - 10), row + 10, col + 10])
            hint['text'] = f'Next: {display_label(simple)}. Choose “{menu}”, then click the object in the dashed box.'
        else:
            hint['text'] = f'Next: {display_label(simple)}. Choose “{menu}” and press Run.'
        return hint

    def _stopcube_hint(self):
        """StopCube's study wait jumps between fixed checkpoints, the last one just before the requested
        crossing. The oracle's own wait/press timing does not map onto that, so the hint follows the
        checkpoints: wait while one is still ahead, then press at the last one."""
        from robomme_plus.common.sim import step_number
        now = step_number(self.env.unwrapped)
        if any(target > now for target in self.env.get_wrapper_attr('_wait_checkpoints')):
            return {'choice': 'wait', 'points': {}}, MENUS[self.task]['wait']
        return {'choice': 'stop', 'points': self._target_points('stop')}, MENUS[self.task]['stop']

    def _covered_target(self, label):
        """Hint action for a target no camera sees (behind the arm or the held object), at its spot."""
        from robomme_plus.control.choices import COVERABLE, action_from_subgoal, hidden_points
        from robomme_plus.evaluation.grounding import label_sources, subgoal_objects
        native = self.env.unwrapped
        index, name, _, segment = label_sources(native)[1]  # the online subgoal, as grounding reads it
        if name != label.get('simple'):
            return None
        entries = getattr(native, 'task_list', ())
        if index is not None and 0 <= index < len(entries) and entries[index].get('name') == name:
            segment = entries[index].get('dual_segment', segment)
        probe = dict(label, targets=[{'front': [0, 0], 'wrist': None}])  # which command, ignoring visibility
        action = action_from_subgoal(self.task, probe, demonstrated_method=self.method)
        if not action or action['choice'] not in COVERABLE:
            return None
        objects = subgoal_objects(segment)
        if len(objects) != 1:
            return None
        target = objects[0]
        frame = self.env.get_wrapper_attr('study_camera_frame')
        points = {view: point for view, found in hidden_points(native, frame, [(target, target)], action['choice']).items()
                  for actor, point in found if actor is target}
        return {'choice': action['choice'], 'points': points} if points else None

    def _target_points(self, choice):
        """A visible point on the object a choice acts on, per camera (for hint boxes)."""
        from robomme_plus.control.choices import candidates_for
        from robomme_plus.evaluation.grounding import CAMERAS, actor_point, camera_segmentation
        native = self.env.unwrapped
        raw = self.env.get_wrapper_attr('study_camera_frame')
        points = {}
        for view, sensor in CAMERAS.items():
            mask = camera_segmentation(raw, sensor)
            for part, _ in candidates_for(native, choice):
                point = None if mask is None else actor_point(part, mask, native.segmentation_id_map)
                if point is not None:
                    points[view] = [int(point[0]), int(point[1])]
                    break
        return points

    def _result(self, obs, info, event):
        import cv2

        images = {}
        for view in ('front', 'wrist'):
            ok, jpeg = cv2.imencode('.jpg', _rgb(obs[f'{view}_rgb_list'][-1])[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])
            if not ok:
                raise RuntimeError('Could not encode camera frame')
            (self.folder/f'turn-{self.turn}-{view}.jpg').write_bytes(jpeg.tobytes())
            images[view] = 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode('ascii')
        frames = len(obs['front_rgb_list'])
        clip = None
        if frames > 1:
            name = f'turn-{self.turn}.mp4'
            self._write_clip(obs, name)
            clip = self._media(name)
            self.segments.append(dict(kind='demo' if self.turn == 0 else 'action', turn=self.turn, file=name, frames=frames))
        status = info.get('status', 'ongoing')
        message = info.get('error_message') or info.get('message') or ''
        if self.turn:
            action = event['action']
            self.history.append(dict(
                turn=self.turn, choice=action['choice'], label=MENUS[self.task].get(action['choice'], ''),
                steps=action.get('steps'), points=action.get('points', {}),
                matched_points=(event['selection'] or {}).get('matched_points', {}), frames=frames, clip=clip,
                status=status, message=message, action_error=bool(info.get('action_error')),
                trial_reset=bool(info.get('trial_reset'))))
        rebuild = clip or self.latest is None or (not self.demo_replay and self.turn == 1)  # demo leaves after move 1
        timeline = self._timeline() if rebuild else self.latest.get('timeline')
        hint = self._hint(info) if self.hints else None
        reason = info.get('failure_reason') if status == 'fail' else 'The robot ran out of time.' if status == 'timeout' else None
        public = dict(turn=self.turn, status=status, done=self.done, frames=frames, failure_reason=reason,
                      control_step=int(info.get('execution_control_steps', 0)), message=message,
                      action_error=bool(info.get('action_error')), trial_reset=bool(info.get('trial_reset')))
        with (self.folder/'events.jsonl').open('a') as log:
            print(json.dumps(dict(**event, **public, remaining_steps=info.get('remaining_steps'),
                                  hint=None if hint is None else {key: hint[key] for key in ('subgoal', 'choice')},
                                  time=datetime.now(timezone.utc).isoformat())), file=log)
        goal = info.get('task_goal', '')
        wait = (dict(kind='checkpoint') if self.task == 'StopCube' else
                dict(kind='steps', options=list(WAIT_STEPS), default=DEFAULT_WAIT_STEPS, fps=self.fps))
        self.latest = dict(**public, task=self.task, goal=goal[0] if isinstance(goal, list) else goal,
                           actions=action_menu(self.task, MENUS, NO_POINT), wait=wait, time=_time(info),
                           images=images, has_demo=any(piece['kind'] == 'demo' for piece in self.segments),
                           timeline=timeline, history=list(self.history), fps=self.fps, hint=hint)
        return self.latest

    def summary(self):
        latest = self.latest or {}
        return dict(commands=self.turn, control_step=latest.get('control_step', 0), status=latest.get('status'))

    def close(self):
        if self.env is not None:
            try:
                self.env.close()
            finally:
                self.env = None
        return self.summary()
