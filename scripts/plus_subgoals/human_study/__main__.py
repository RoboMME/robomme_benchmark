"""RoboMME-Plus human study.

    PYTHONPATH="$PWD/src:$PWD/scripts/plus_subgoals" .venv/bin/python -m human_study init --participants 16
    PYTHONPATH="$PWD/src:$PWD/scripts/plus_subgoals" .venv/bin/python -m human_study serve --host 0.0.0.0
    PYTHONPATH="$PWD/src:$PWD/scripts/plus_subgoals" .venv/bin/python -m human_study status
"""

import argparse
import collections
import json
from pathlib import Path

DEFAULT_ROOT = Path('runs/human_study')


def episode_counts(split):
    from robomme_plus import BenchmarkEnvBuilder
    return {task: BenchmarkEnvBuilder(task, dataset=split, action_space='multi_choice').get_episode_num()
            for task in BenchmarkEnvBuilder.get_task_list()}


def command_init(args):
    from robomme_plus import BenchmarkEnvBuilder
    from .plan import create_study
    names = [name.strip().lower() for name in args.names] if args.names else [
        f'p{index:02d}' for index in range(1, args.participants + 1)]
    tasks = BenchmarkEnvBuilder.get_task_list()
    study = create_study(args.root, names, tasks, episode_counts(args.test_split), episode_counts(args.practice_split),
                         test_split=args.test_split, practice_split=args.practice_split,
                         demo_replay=not args.no_demo_replay, all_tasks=args.all_tasks)
    if args.sandbox:
        from .plan import add_participant, build_blocks
        every = build_blocks(names, tasks, episode_counts(args.test_split), episode_counts(args.practice_split), all_tasks=True)
        add_participant(args.root, 'sandbox', every[names[0]], debug=True)
        print('Added debug participant sandbox (all 16 tasks; left out of all statistics)')
    rounds = {user: sum(len(block['episodes']) for block in entry['blocks']) for user, entry in study['participants'].items()}
    print(f'Created a study for {len(names)} participants in {args.root}')
    tasks_each = {len(entry['blocks']) for entry in study['participants'].values()}
    print(f'Per person: {min(tasks_each)} tasks, {min(rounds.values())}-{max(rounds.values())} test episodes, '
          'plus a guided and a practice round per task')
    print('Personal links: python -m human_study --root ... links --base-url <address of the site>')


def command_serve(args):
    from .plan import Study
    from .server import StudyApp, serve
    from .workers import WorkerPool
    study = Study(args.root)
    limit = args.max_simulators or len(study.users) + 2  # everyone can have a round open at once
    app = StudyApp(study, WorkerPool(limit=limit, idle_seconds=args.idle_minutes*60),
                   secure_cookies=args.secure_cookies)
    serve(app, args.host, args.port)


def command_status(args):
    from .plan import Study
    study = Study(args.root)
    print(f'{"user":8s} {"rounds":>9s} {"success":>8s} {"practice":>9s} {"interrupted":>12s}  current task        last activity')
    for user in study.users:
        overview, progress = study.overview(user), study.progress(user)
        step = study.next_step(user)
        current = ("finished" if study.finished(user) else "choosing a task" if step is None
                   else f"{step['block'] + 1:2d}/{step['blocks']} {step['task']}")
        attempts = progress['attempts']
        last = max((item['ended'] or item['started'] for item in attempts), default='-')
        label = user + ('*' if study.is_debug(user) else '')
        print(f'{label:8s} {overview["finished_rounds"]:>4d}/{overview["total_rounds"]:<4d} '
              f'{sum(block["successes"] for block in overview["blocks"]):>8d} '
              f'{sum(item["kind"] != "test" for item in attempts):>9d} '
              f'{sum(item["outcome"] == "interrupted" for item in attempts):>12d}  {current:19s} {last}')


def command_results(args):
    from .plan import Study
    study = Study(args.root)
    table = collections.defaultdict(collections.Counter)
    rows = []
    for user in study.users:
        if study.is_debug(user):
            continue  # debug accounts (sandbox) never count
        latest = {}
        for item in study.progress(user)['attempts']:
            if item['kind'] == 'test' and item['outcome'] not in (None, 'interrupted'):
                latest[(item['task'], item['episode'])] = item
        for (task, episode), item in sorted(latest.items()):
            table[task][item['outcome']] += 1
            rows.append(dict(user=user, task=task, episode=episode, outcome=item['outcome'], attempt=item['attempt'],
                             commands=item.get('commands'), control_step=item.get('control_step')))
    outcomes = ('success', 'fail', 'timeout', 'gave_up')
    retried = sum(row['attempt'] > 1 for row in rows)
    print(f'{"task":18s} {"done":>5s} ' + ' '.join(f'{name:>8s}' for name in outcomes) + '  success rate')
    for task, counts in sorted(table.items()):
        done = sum(counts.values())
        print(f'{task:18s} {done:5d} ' + ' '.join(f'{counts[name]:8d}' for name in outcomes) +
              f'  {counts["success"]/done:6.1%}')
    if retried:
        print(f'{retried} rounds finished on a retry after an interruption (attempt > 1 in --json)')
    if args.json:
        args.json.write_text(json.dumps(rows, indent=2))
        print(f'Wrote {len(rows)} rounds to {args.json}')


def read_password(prompt):
    """Prompt without echo, or read one line from a pipe; never from the command line."""
    import getpass
    import sys
    return getpass.getpass(prompt) if sys.stdin.isatty() else sys.stdin.readline()


def command_links(args):
    from .plan import Study
    study = Study(args.root)
    base = args.base_url.rstrip('/')
    for user in study.users:
        print(f'{user}\t{base}/{user}' + ('\t(debug)' if study.is_debug(user) else ''))
    print(f'statistics\t{base}/admin')


def command_rename(args):
    from .plan import rename_participant
    rename_participant(args.root, args.old, args.new)
    print(f'{args.old} is now {args.new}: the link ends in /{args.new.strip().lower()} (restart the server if it is running)')


def command_set_admin(args):
    from .plan import set_admin
    password = read_password(f'Password for admin {args.name}: ')
    set_admin(args.root, args.name, password)
    note = ' (short passwords are easy to guess; use a longer one if the site is reachable by others)' \
        if len(password.strip()) < 8 else ''
    print(f'Admin account {args.name} saved. It sees statistics only{note}.')


def command_reset_progress(args):
    from .plan import reset_progress
    archive = reset_progress(args.root, args.user, force=args.force)
    print(f'{args.user} starts from scratch' + (f'; old progress moved to {archive}' if archive else '') +
          '. If the server is running, use the Reset button on the admin dashboard instead, or restart the server.')


def main():
    parser = argparse.ArgumentParser(prog='human_study', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT, help=f'study folder (default {DEFAULT_ROOT})')
    commands = parser.add_subparsers(dest='command', required=True)
    init = commands.add_parser('init', help='create the participants and their task/episode plan')
    init.add_argument('--participants', type=int, default=16)
    init.add_argument('--names', nargs='+', help='participant names (also their links) instead of p01..pNN')
    init.add_argument('--all-tasks', action='store_true',
                      help='everyone does all 16 tasks (default: 8 each, with twice the test episodes per task)')
    init.add_argument('--test-split', default='test')
    init.add_argument('--practice-split', default='train')
    init.add_argument('--no-demo-replay', action='store_true', help='hide the demonstration after the first move')
    init.add_argument('--sandbox', action='store_true', help='also add a debug participant "sandbox" (not in statistics)')
    init.set_defaults(run=command_init)
    server = commands.add_parser('serve', help='run the study website')
    server.add_argument('--host', default='127.0.0.1', help='use 0.0.0.0 to accept other computers')
    server.add_argument('--port', type=int, default=8877)
    server.add_argument('--max-simulators', type=int, help='default: one per participant, plus two')
    server.add_argument('--idle-minutes', type=float, default=30, help='stop an idle simulator between rounds')
    server.add_argument('--secure-cookies', action='store_true', help='set when serving over HTTPS')
    server.set_defaults(run=command_serve)
    commands.add_parser('status', help='progress per participant').set_defaults(run=command_status)
    results = commands.add_parser('results', help='test outcomes per task')
    results.add_argument('--json', type=Path, help='also write one row per finished test round')
    results.set_defaults(run=command_results)
    links = commands.add_parser('links', help='print each participant\'s personal link')
    links.add_argument('--base-url', default='http://127.0.0.1:8877', help='address participants use for the site')
    links.set_defaults(run=command_links)
    rename = commands.add_parser('rename', help='change a participant\'s name and link, keeping plan and progress')
    rename.add_argument('old')
    rename.add_argument('new')
    rename.set_defaults(run=command_rename)
    restart = commands.add_parser('reset-progress', help='archive a debug participant\'s progress (e.g. sandbox)')
    restart.add_argument('user')
    restart.add_argument('--force', action='store_true', help='also allow a real participant (rarely what you want)')
    restart.set_defaults(run=command_reset_progress)
    admin = commands.add_parser('set-admin', help='create or update a statistics-only admin account (password prompted)')
    admin.add_argument('name', nargs='?', default='admin')
    admin.set_defaults(run=command_set_admin)
    args = parser.parse_args()
    if args.command == 'init' and not args.names and args.participants < 1:
        parser.error('--participants must be positive')
    args.run(args)


if __name__ == '__main__':
    main()
