"""Check exported subgoal annotations (``robomme_plus.subgoals.export``): identity, timing, grounding.

    python -m robomme_plus.subgoals.validate --root out
"""

import argparse
import json
import subprocess
from fractions import Fraction
from pathlib import Path

from robomme_plus import BenchmarkEnvBuilder
from robomme_plus.subgoals.rules import relabeled


def audit(folder, check=None):
    """Raise on any inconsistency in one exported episode; return per-episode counts.

    ``check(task, label)`` may validate extra label fields. An optional ``views.mp4`` must have one
    frame per annotation.
    """
    header = json.loads((folder/'episode.json').read_text())
    rows = json.loads((folder/'frames.json').read_text())
    width, height = header['width'], header['height']
    if len(rows) != header['frames']:
        raise ValueError(f'{folder}: {len(rows)} annotations for {header["frames"]} frames')
    if (folder/'views.mp4').exists():
        video = json.loads(subprocess.check_output([
            'ffprobe', '-v', 'error', '-select_streams', 'v:0', '-count_frames', '-show_entries',
            'stream=width,height,avg_frame_rate,nb_read_frames', '-of', 'json', str(folder/'views.mp4')]))['streams'][0]
        if (int(video['nb_read_frames']) != len(rows) or (video['width'], video['height']) != (2*width, height)
                or Fraction(video['avg_frame_rate']) != header['fps']):
            raise ValueError(f'{folder}: video and annotations do not align')
    counts = dict(frames=len(rows), wrist_only=0, front_only=0, both=0, neither=0, nonspatial=0,
                  different_instructions=0, unresolved=0, nonzero_rgb_mae=0, held_online_targets=0)
    previous, recorded = -1, set()
    for index, row in enumerate(rows):
        source, planner = row['source']['simple_subgoal'], row['planner']['simple']
        # the planner clock may keep an earlier recorded subgoal until its movement has ended
        held = index and planner == rows[index - 1]['planner']['simple'] and planner in recorded
        if (index != row['frame'] or row['demo'] != (index < header['demo_frames']) or
                row['native_step'] <= previous or
                (source != planner and not held and not relabeled(header['task'], source, planner))):
            raise ValueError(f'{folder} frame {index}: inconsistent identity')
        previous = row['native_step']
        recorded.update((source, planner))  # a planner text accepted once may be held on
        for track in ('planner', 'online'):
            start, end = row['timing'][track]
            if not (0 <= start <= index <= end < len(rows)):
                raise ValueError(f'{folder} frame {index}: invalid {track} interval')
            if index:
                before = rows[index - 1]
                changed = row['demo'] != before['demo'] or row[track]['simple'] != before[track]['simple']
                if (changed != (start == index) or
                        (changed and before['timing'][track][1] != index - 1) or
                        (not changed and before['timing'][track] != [start, end])):
                    raise ValueError(f'{folder} frame {index}: incorrect {track} boundary')
        counts['different_instructions'] += row['planner']['simple'] != row['online']['simple']
        counts['unresolved'] += bool(row['planner'].get('unresolved'))
        counts['nonzero_rgb_mae'] += any(row['rgb_mae'].values())
        if header.get('online_grounding') == 'dynamic-visible-unheld':
            label = row['online']
            states = label.get('target_states', [])
            if len(states) != len(label['targets']):
                raise ValueError(f'{folder} frame {index}: missing online grounding state')
            for state, target in zip(states, label['targets']):
                seen = any(point is not None for point in target.values())  # held: the pre-grasp point, if any
                if state not in ('held', 'visible', 'not_visible') or (state != 'held' and (state == 'visible') != seen):
                    raise ValueError(f'{folder} frame {index}: inconsistent online grounding state')
                counts['held_online_targets'] += state == 'held'
        for track in ('planner', 'online'):
            label = row[track]
            if label.get('grounded_front') is None:
                raise ValueError(f'{folder} frame {index}: missing grounded_front')
            if check is not None:
                check(header['task'], label)
            for target in label['targets']:
                if set(target) != {'front', 'wrist'}:
                    raise ValueError(f'{folder} frame {index}: missing view')
                for point in target.values():
                    if point is not None and not (0 <= point[0] < height and 0 <= point[1] < width):
                        raise ValueError(f'{folder} frame {index}: pixel out of bounds')
        targets = row['planner']['targets']
        if not targets:
            counts['nonspatial'] += 1
        for target in targets:
            front, wrist = target['front'] is not None, target['wrist'] is not None
            counts['both' if front and wrist else 'front_only' if front else 'wrist_only' if wrist else 'neither'] += 1
    return counts


def main(argv=None, check=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, required=True, help='Folder passed to robomme_plus.subgoals.export')
    args = parser.parse_args(argv)
    results, missing = {}, []
    for task in BenchmarkEnvBuilder.get_task_list():
        for index in range(BenchmarkEnvBuilder(task, dataset='train').get_episode_num()):
            name = f'{task}-{index}'
            folder = args.root/'episodes'/name
            if not folder.is_dir():
                missing.append(name)
            else:
                results[name] = audit(folder, check)
    totals = {key: sum(item[key] for item in results.values()) for key in next(iter(results.values()), {})}
    report = dict(episodes=len(results), missing=missing, totals=totals, per_episode=results)
    (args.root/'validation.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({key: value for key, value in report.items() if key != 'per_episode'}))
    return int(bool(missing))


if __name__ == '__main__':
    raise SystemExit(main())
