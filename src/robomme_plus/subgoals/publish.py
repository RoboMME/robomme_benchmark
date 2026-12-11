"""Add the RoboMME-Plus subgoal annotations to local copies of the released training data.

Additive only: every existing file stays byte-identical. Both repositories gain the same ``subgoals/``
directory (README, one JSONL per episode, validation); the LeRobot copy also gets
``subgoals/subgoals.parquet``. ``manifest.json`` lists the new files and ``README.md`` gains a short
Subgoals section. Nothing is uploaded.

Run (pyarrow must match the project's NumPy 1.x):
    uv run --with "pyarrow<17" python -m robomme_plus.subgoals.publish --annotations out/episodes \
        --h5-repo robomme_plus_data_h5 --lerobot-repo robomme_plus_data_lerobot

``--annotations`` is the ``episodes/`` folder written by ``python -m robomme_plus.subgoals.export``.
"""

import argparse
import glob
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import h5py

from robomme_plus.subgoals import rules

SCHEMA = 'robomme-plus-subgoals/1'
REPO = Path(__file__).resolve().parents[3]  # the source checkout, for the recorded code revision


def text(dataset):
    value = dataset[()]
    value = value.item() if getattr(value, 'shape', None) == (1,) else value
    return value.decode() if isinstance(value, bytes) else str(value)


def track(label, interval, online):
    out = dict(simple=label['simple'], grounded=label['grounded'], grounded_front=label['grounded_front'],
               targets=label['targets'], interval=interval)
    if online:
        out['target_states'] = label.get('target_states', [])
    return out


def episode_records(rows, episode_index):
    return [dict(frame_index=row['frame'], episode_index=episode_index, is_video_demo=row['demo'],
                 planner=track(row['planner'], row['timing']['planner'], False),
                 online=track(row['online'], row['timing']['online'], True)) for row in rows]


def check_h5(h5_repo, task, task_episode, rows):
    """Frame-by-frame alignment with the released H5 (phase, native tick, legacy subgoal strings)."""
    with h5py.File(h5_repo/'h5'/f'record_dataset_{task}.h5', 'r') as dataset:
        episode = dataset[f'episode_{task_episode}']
        if int(episode.attrs['frames']) != len(rows):
            raise ValueError(f'{task} {task_episode}: H5 has {episode.attrs["frames"]} frames, annotations {len(rows)}')
        for row in rows:
            info = episode[f'timestep_{row["frame"]}/info']
            if (bool(info['is_video_demo'][()]) != row['demo'] or int(info['native_control_step'][()]) != row['native_step']
                    or any(text(info[key]) != row['source'][key] for key in row['source'])):
                raise ValueError(f'{task} {task_episode} frame {row["frame"]}: H5 alignment failed')


def check_lerobot(frame, episode_index, rows):
    if len(frame) != len(rows) or frame['frame_index'].tolist() != list(range(len(rows))):
        raise ValueError(f'LeRobot episode {episode_index}: {len(frame)} rows for {len(rows)} frames')
    if [bool(value) for value in frame['is_video_demo']] != [row['demo'] for row in rows]:
        raise ValueError(f'LeRobot episode {episode_index}: is_video_demo differs')


def flat_rows(task, task_episode, records):
    for record in records:
        row = dict(episode_index=record['episode_index'], frame_index=record['frame_index'], task=task,
                   task_episode=task_episode, is_video_demo=record['is_video_demo'])
        for name in ('planner', 'online'):
            label = record[name]
            row.update({f'{name}_simple': label['simple'], f'{name}_grounded': label['grounded'],
                        f'{name}_grounded_front': label['grounded_front'], f'{name}_targets': json.dumps(label['targets']),
                        f'{name}_interval_start': label['interval'][0], f'{name}_interval_end': label['interval'][1]})
        row['online_target_states'] = json.dumps(record['online']['target_states'])
        yield row


def code_revision():
    head = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', '--', 'src/robomme_plus', 'scripts/plus_subgoals'],
                                cwd=REPO, capture_output=True, text=True).stdout.strip())
    return head, dirty


README = """# RoboMME-Plus subgoals

Per-frame language subgoals for all {episodes} episodes ({frames:,} frames) of this release, on two clocks.
The released `simple_subgoal*` / `grounded_subgoal*` fields (H5 `info/`, LeRobot `subtask_*`) are
unchanged; these files are an additional, updated annotation.

- **planner**: the data-generation clock. One subgoal covers one complete planned movement, e.g.
  "pick up the cube" lasts through the lift, and a press or a put-down (lower, release, move up)
  lasts until the gripper is back up.
- **online**: the task-state clock. It switches as soon as the state is reached (cube grasped,
  button down), so it usually changes first.

## Files

- `<Task>/episode_<k>.jsonl` has one line per frame, in order. Line `t` is H5
  `record_dataset_<Task>.h5/episode_<k>/timestep_<t>` and LeRobot
  (`episode_index`, `frame_index = t`). Use `meta/source_episodes.json` for the global index.
- `subgoals.parquet` (LeRobot copy only) is the same content as flat columns. Join on
  (`episode_index`, `frame_index`). `*_targets` and `online_target_states` are JSON strings.
- `validation.json` records the alignment checks this annotation passed.

Each line looks like this:

```json
{example}
```

- `simple` is the plain instruction. `grounded` gives each referent in both cameras,
  `<front: [row, col]; wrist: [row, col]>`, listing only the views that see it. If no camera sees a
  referent, `grounded` is the simple text. `grounded_front` is the regular RoboMME form,
  `<row, col>` in the front image; it equals the simple text when the front camera does not see the
  referent. Pixels are [row, column] in the 256×256 images.
- `targets` lists the referents in placeholder order; `null` means that view does not see it.
- `interval` is the inclusive [first, last] frame of this instruction within its phase
  (demonstration or execution).
- `target_states` (online) is `visible`, `not_visible` or `held` per target.

## Rules

- The planner keeps a subgoal until the movement in progress has ended. That is when the arm and
  gripper rest (below {rest} per step). For a press or a put-down, the gripper must also be back up
  {lift} m above the bottom of its descent.
- Planner points are taken at the start of a subgoal and checked again every {refresh} frames. They
  are updated if a point moved {moved} px or more in either camera. A grasped object keeps its point
  from before the grasp, on both tracks.
- A `remain static` shorter than {min_static} frames is merged into its neighbouring subgoal. BinFill
  waits for a conveyor cube are `remain static`.
- StopCube's press starts when the gripper starts to move down.
- MoveCube is split into tool-use subgoals: "pick up the hook/stick/pan/ball" or "grasp the cue",
  then "use the hook to pull the cube at <…> to the target at <…>" (stick: push, pan: carry,
  cue: strike; ball: "put the ball on the ramp at <…> to knock the cube to the target at <…>"). For
  the ball, "remain static" while it rolls.

The same labels can be produced live: in the RoboMME-Plus simulator, pass `include_dual_subgoals=True`
to `make_env_for_episode` (training split) and read `info['dual_subgoals']['planner'|'online']`
at every step. Live labels are causal. A `remain static` appears once it has lasted {min_static}
frames, and a StopCube press is labeled after 3 moving frames.

Generated by `python -m robomme_plus.subgoals.publish` (RoboMME code, `robomme_plus.subgoals`).
"""

SECTION = """
## Subgoals

`subgoals/` adds updated per-frame language subgoals for all 50 episodes. The original subgoal
fields ({original}) are unchanged.

{files}

Each line has `frame_index`, `episode_index` ({index}), `is_video_demo` and two subgoal tracks:

- `planner`: one subgoal per complete movement. A pick includes the lift; a press or a put-down
  includes moving back up.
- `online`: switches as soon as the task state is reached (e.g. the cube is grasped), usually earlier.

| Field (per track) | Meaning |
| --- | --- |
| `simple` | Plain instruction, e.g. `pick up the first red cube` |
| `grounded_front` | Front-camera grounding, regular RoboMME format: `... at <row, col>` |
| `grounded` | Front + wrist grounding: `... at <front: [row, col]; wrist: [row, col]>` |
| `targets` | Per referent `{{"front": [row, col], "wrist": [row, col]}}`; `null` = not visible in that view |
| `interval` | Inclusive `[first, last]` frame of the current subgoal |
| `target_states` | Online only: `visible`, `not_visible` or `held` per target |

Pixels are [row, column] in the 256×256 images. If no camera sees a referent, the grounded text
equals the simple text. Rules and an example line: `subgoals/README.md`.
"""

FILES = {
    'h5': "`subgoals/<Task>/episode_<k>.jsonl` holds one JSON line per frame: line `t` is "
          "`h5/record_dataset_<Task>.h5` → `episode_<k>/timestep_<t>`.",
    'lerobot': "`subgoals/<Task>/episode_<k>.jsonl` holds one JSON line per frame: line `t` is "
               "`frame_index == t` of that episode. `subgoals/subgoals.parquet` has the same content as flat columns "
               "(join on `episode_index`, `frame_index`; `*_targets` and `online_target_states` are JSON strings).",
}
ORIGINAL = {'h5': '`info/*subgoal*`', 'lerobot': '`subtask_*` and `meta/subtasks.parquet`'}
INDEX = {'h5': 'the global index used by the LeRobot release', 'lerobot': 'global, as in `meta/source_episodes.json`'}

def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def finish_repo(repo, revision):
    manifest = json.loads((repo/'manifest.json').read_text())
    files = [entry for entry in manifest['files'] if not entry['path'].startswith('subgoals/')]
    for path in sorted((repo/'subgoals').rglob('*')):
        if path.is_file():
            files.append(dict(path=str(path.relative_to(repo)), bytes=path.stat().st_size, sha256=sha256(path)))
    manifest['files'] = files
    manifest['subgoals'] = dict(schema=SCHEMA, directory='subgoals/', code_revision=revision)
    (repo/'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    kind = 'lerobot' if (repo/'meta/info.json').exists() else 'h5'
    section = SECTION.format(files=FILES[kind], original=ORIGINAL[kind], index=INDEX[kind])
    readme = (repo/'README.md').read_text()
    if '\n## Subgoals\n' in readme:  # replace an earlier version of this section
        begin = readme.index('\n## Subgoals\n')
        end = readme.find('\nDownload v2 with', begin)
        readme = readme[:begin] + readme[end if end >= 0 else len(readme):]
    anchor = readme.find('\nDownload v2 with')
    readme = readme[:anchor] + section + readme[anchor:] if anchor >= 0 else readme + section
    (repo/'README.md').write_text(readme)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--annotations', '--atlas', dest='atlas', type=Path, required=True,
                        help='episodes/ folder from robomme_plus.subgoals.export')
    parser.add_argument('--h5-repo', type=Path, required=True)
    parser.add_argument('--lerobot-repo', type=Path, required=True)
    parser.add_argument('--force', action='store_true', help='Replace an existing subgoals/ directory')
    args = parser.parse_args()
    import pandas as pd

    for repo in (args.h5_repo, args.lerobot_repo):
        if (repo/'subgoals').exists():
            if not args.force:
                raise SystemExit(f'{repo/"subgoals"} exists; pass --force to rebuild it')
            shutil.rmtree(repo/'subgoals')
    sources = json.loads((args.lerobot_repo/'meta/source_episodes.json').read_text())
    columns = ['episode_index', 'frame_index', 'is_video_demo']
    lerobot = pd.concat(pd.read_parquet(path, columns=columns)
                        for path in sorted(glob.glob(str(args.lerobot_repo/'data/*/*.parquet'))))
    flat, report, example = [], [], None
    for source in sources:
        task, task_episode, episode_index = source['task'], source['task_episode'], source['episode_index']
        folder = args.atlas/f'{task}-{task_episode}'
        header = json.loads((folder/'episode.json').read_text())
        rows = json.loads((folder/'frames.json').read_text())
        if header['seed'] != source['seed'] or len(rows) != source['frames']:
            raise ValueError(f'{task} {task_episode}: annotation does not match the release')
        check_h5(args.h5_repo, task, task_episode, rows)
        check_lerobot(lerobot[lerobot.episode_index == episode_index].sort_values('frame_index'), episode_index, rows)
        records = episode_records(rows, episode_index)
        body = ''.join(json.dumps(record, separators=(',', ':')) + '\n' for record in records)
        for repo in (args.h5_repo, args.lerobot_repo):
            target = repo/'subgoals'/task/f'episode_{task_episode}.jsonl'
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(body)
        flat.extend(flat_rows(task, task_episode, records))
        if task == 'BinFill' and task_episode == 0:
            example = json.dumps(records[100], indent=1)
        report.append(dict(task=task, task_episode=task_episode, episode_index=episode_index, frames=len(rows),
                           planner_subgoals=len({tuple(r['planner']['interval']) for r in records}),
                           online_subgoals=len({tuple(r['online']['interval']) for r in records}),
                           frames_planner_differs=sum(r['planner']['simple'] != r['online']['simple'] for r in records)))
    head, dirty = code_revision()
    revision = head + ('+uncommitted' if dirty else '')
    validation = dict(schema=SCHEMA, code_revision=revision, episodes=len(report), frames=sum(r['frames'] for r in report),
                      checks=['frame count, seed, phase (is_video_demo) and native control step equal the H5',
                              'the four original H5 subgoal strings equal those the annotation was built from',
                              'LeRobot rows per episode, frame_index order and is_video_demo match'],
                      per_episode=report)
    readme = README.format(episodes=len(report), frames=validation['frames'], example=example, rest=rules.REST,
                           lift=rules.LIFT, refresh=rules.REFRESH_FRAMES, moved=rules.MOVED_PX,
                           min_static=rules.MIN_STATIC, revision=head[:12], dirty=' (with uncommitted changes)' if dirty else '')
    for repo in (args.h5_repo, args.lerobot_repo):
        (repo/'subgoals/README.md').write_text(readme)
        (repo/'subgoals/validation.json').write_text(json.dumps(validation, indent=2) + '\n')
    pd.DataFrame(flat).to_parquet(args.lerobot_repo/'subgoals/subgoals.parquet', index=False)
    for repo in (args.h5_repo, args.lerobot_repo):
        finish_repo(repo, revision)
    print(json.dumps({key: validation[key] for key in ('episodes', 'frames', 'code_revision')}))


if __name__ == '__main__':
    main()
