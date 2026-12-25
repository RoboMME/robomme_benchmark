"""Researcher statistics for the admin dashboard. Reads plan and progress files only."""

from .plan import PLAYED, TRAINING_KINDS, utc_now

OUTCOMES = ('success', 'fail', 'timeout', 'gave_up')
LEVEL_ORDER = ('easy', 'medium', 'hard', 'hook', 'poke', 'scoop', 'ball', 'cue')


def episode_levels(split, tasks):
    """Difficulty per test episode (MoveCube: its method), for the per-level breakdown."""
    from robomme_plus import BenchmarkEnvBuilder
    levels = {}
    for task in tasks:
        builder = BenchmarkEnvBuilder(task, dataset=split)
        levels[task] = {}
        for episode in range(builder.get_episode_num()):
            record = builder.get_episode_metadata(episode)
            levels[task][episode] = record.get('difficulty') or record.get('variant') or 'other'
    return levels


def latest_tests(attempts):
    """The latest finished attempt of each test episode (retries replace interrupted ones)."""
    latest = {}
    for item in attempts:
        if item['kind'] == 'test' and item['outcome'] in OUTCOMES:
            latest[(item['task'], item['episode'])] = item
    return latest


def summarize(study, titles, levels=None, live=None, simulators=0):
    """``titles`` maps task -> display title, in the order tasks are listed."""
    levels, live = levels or {}, live or {}
    tasks = {task: dict(task=task, title=title, planned=0, done=0, levels={}, **{name: 0 for name in OUTCOMES})
             for task, title in titles.items()}
    people, recent = [], []
    for user in study.users:
        blocks = study.blocks(user)
        progress = study.progress(user)
        attempts = progress['attempts']
        latest = latest_tests(attempts)
        debug = study.is_debug(user)
        for block in blocks if not debug else ():
            tasks[block['task']]['planned'] += len(block['episodes'])
        for (task, episode), item in latest.items() if not debug else ():
            row = tasks[task]
            row['done'] += 1
            row[item['outcome']] += 1
            cell = row['levels'].setdefault(levels.get(task, {}).get(episode, 'other'), [0, 0])
            cell[0] += item['outcome'] == 'success'
            cell[1] += 1
        step = study.next_step(user)  # the open task, if any
        state = ('finished' if study.finished(user) else live.get(user) or
                 ('idle' if step else 'choosing a task' if attempts or progress['intro_done'] else 'not started'))
        people.append(dict(
            user=user, debug=debug, planned=sum(len(block['episodes']) for block in blocks), done=len(latest),
            success=sum(item['outcome'] == 'success' for item in latest.values()),
            practice=sum(item['kind'] in TRAINING_KINDS and item['outcome'] in PLAYED for item in attempts),
            interrupted=sum(item['outcome'] == 'interrupted' for item in attempts), state=state,
            current=None if step is None else dict(block=step['block'] + 1, blocks=step['blocks'], title=titles[step['task']],
                                                   kind=step['kind'], round=step['round'], rounds=step['rounds']),
            last=max((item['ended'] or item['started'] for item in attempts), default=None)))
        recent += [dict(user=user, debug=debug, title=titles[item['task']], kind=item['kind'], round=item['round'],
                        rounds=next((len(block['episodes']) for block in blocks if block['task'] == item['task']), 0),
                        outcome=item['outcome'], commands=item.get('commands'), ended=item['ended'], order=order)
                   for order, item in enumerate(attempts) if item['outcome'] is not None]
    for row in tasks.values():
        row['levels'] = [dict(level=name, success=row['levels'][name][0], done=row['levels'][name][1])
                         for name in sorted(row['levels'], key=lambda key: (LEVEL_ORDER + (key,)).index(key))]
    recent.sort(key=lambda item: (item['ended'] or '', item.pop('order')), reverse=True)  # ties: later attempt first
    real = [person for person in people if not person['debug']]  # debug accounts never count
    totals = dict(participants=len(real), started=sum(person['state'] != 'not started' for person in real),
                  finished=sum(person['state'] == 'finished' for person in real),
                  planned=sum(person['planned'] for person in real), done=sum(person['done'] for person in real),
                  success=sum(person['success'] for person in real),
                  practice=sum(person['practice'] for person in real),
                  interrupted=sum(person['interrupted'] for person in real),
                  in_round=sum(person['state'] == 'in a round' for person in real), simulators=simulators)
    return dict(generated=utc_now(), totals=totals, tasks=list(tasks.values()), people=people, recent=recent[:30])
