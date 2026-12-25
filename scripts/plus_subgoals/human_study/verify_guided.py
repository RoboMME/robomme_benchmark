"""Check which training episodes a participant can pass by following the guided-round hints.

Each episode is played as a participant would: take the hinted action, click the middle of the
hinted box, press Run. An episode is verified when that ends in success. The result is written to
``guided_episodes.json`` next to this file; guided rounds then use only verified episodes (practice
rounds and testing still use every episode).

    PYTHONPATH="$PWD/src:$PWD/scripts/plus_subgoals" .venv/bin/python -m human_study.verify_guided --workers 8
"""

import argparse
import json
import multiprocessing
import tempfile
import time
from pathlib import Path

from .plan import GUIDED_FILE

MAX_TURNS = 60


def follow_hints(task, episode):
    """Play one guided round by following every hint; return a summary of what happened."""
    from .episode import EpisodeRunner

    runner = EpisodeRunner(task, 'train', episode, Path(tempfile.mkdtemp(prefix=f'guided-{task}-')) / 'run', '/media/x',
                           hints=True)
    started, actions, errors, stalls, verdict, state = time.time(), [], [], 0, None, {}
    try:
        state = runner.start()
        for turn in range(MAX_TURNS):
            hint = state['hint']
            if state['done']:
                break
            if not hint or not hint.get('choice'):
                verdict = f'no usable hint: {(hint or {}).get("text", "none")}'
                break
            action = {'choice': hint['choice'], 'points': {}}
            if hint.get('boxes'):
                view, (top, left, bottom, right) = next(iter(hint['boxes'].items()))
                action['points'] = {view: [(top + bottom) // 2, (left + right) // 2]}
            try:
                state = runner.step(turn, action)
            except ValueError as error:
                verdict = f'hint click rejected: {error}'
                break
            actions.append(hint['choice'] + ('!' if state['action_error'] else ''))
            if state['action_error']:
                errors.append(f'{hint["choice"]}: {state["message"][:120]}')
            stalls = stalls + 1 if state['frames'] <= 1 else 0
            if stalls >= 3:
                verdict = f'stuck: {hint["choice"]} makes no progress'
                break
        status = state['status']
    except Exception as error:  # a crash is a failed verification, never a pass
        status, verdict = 'error', f'{type(error).__name__}: {error}'
    finally:
        try:
            runner.close()
        except Exception:
            pass
    return dict(task=task, episode=episode, status=status, reason=(state or {}).get('failure_reason'),
                verdict=verdict, actions=' '.join(actions), errors=errors, seconds=round(time.time() - started))


def _run(item):
    return follow_hints(*item)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--tasks', nargs='+')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, default=GUIDED_FILE)
    args = parser.parse_args(argv)
    from robomme_plus import BenchmarkEnvBuilder
    tasks = args.tasks or BenchmarkEnvBuilder.get_task_list()
    items = [(task, episode) for task in tasks for episode in range(BenchmarkEnvBuilder(task, dataset='train').get_episode_num())]
    with multiprocessing.get_context('spawn').Pool(args.workers, maxtasksperchild=1) as pool:
        results = []
        for result in pool.imap_unordered(_run, items):
            results.append(result)
            print(json.dumps({key: result[key] for key in ('task', 'episode', 'status', 'verdict', 'seconds')}), flush=True)
    previous = json.loads(args.output.read_text()) if args.output.exists() else {}
    episodes = dict(previous.get('episodes', {}))
    for task in tasks:
        episodes[task] = sorted(r['episode'] for r in results if r['task'] == task and r['status'] == 'success')
    report = dict(generated=time.strftime('%Y-%m-%dT%H:%M:%S'), method='follow every guided hint; click the middle of the hinted box',
                  episodes=episodes, results=sorted(results, key=lambda r: (r['task'], r['episode'])) +
                  [r for r in previous.get('results', []) if r['task'] not in tasks])
    args.output.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({task: episodes[task] for task in tasks}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
