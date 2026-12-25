"""Study plan, participants and per-participant progress. No simulator imports.

Layout of a study root::

    study.json        task blocks per participant (editable before the study starts)
    admins.json       password hashes for the statistics page (``set-admin``)
    participants/<user>/progress.json     every attempt, append-only
    participants/<user>/<NN>-<Task>/<kind>-<episode>-try<k>/   frames, clips, events.jsonl
"""

import hashlib
import hmac
import json
import os
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 'robomme-plus-human-study/1'
# Each task: a guided round (hints) and a practice round (no hints) on training episodes, each
# repeated on another training episode until it succeeds; then the held-out test rounds.
TRAINING_KINDS = ('guided', 'practice')
# Training episodes verified passable by following the guided hints (written by
# ``python -m human_study.verify_guided``). Guided rounds use only these; practice and testing use all.
GUIDED_FILE = Path(__file__).with_name('guided_episodes.json')


def task_suite(task):
    """(suite, position in the benchmark's task order) for grouping the welcome page."""
    from robomme_plus.registry import TASKS
    names = list(TASKS)
    return (TASKS[task].suite, names.index(task)) if task in TASKS else ('other', len(names))


def guided_pool(task, practice):
    """The training episodes a task's guided round may use: the verified ones, else all of them."""
    try:
        verified = json.loads(GUIDED_FILE.read_text()).get('episodes', {}).get(task)
    except (OSError, ValueError):
        verified = None
    pool = [episode for episode in practice if verified is not None and episode in verified]
    return pool or list(practice)


# Outcomes that complete a test round ('gave_up' counts as not successful). Training rounds are
# complete only on 'success'. 'interrupted' (server restart or simulator crash) never completes a round.
FINISHED = frozenset({'success', 'fail', 'timeout', 'gave_up'})
PLAYED = frozenset({'success', 'fail', 'timeout'})
PBKDF2_ITERATIONS = 240_000
RESERVED_NAMES = frozenset({'admin', 'api', 'media'})  # website paths, not participant links
USERNAME_CHARS = set('abcdefghijklmnopqrstuvwxyz0123456789_-')


def utc_now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')


def williams_row(count):
    """First row of a Williams design: 0, 1, n-1, 2, n-2, ... (balances first-order carryover)."""
    row, low, high = [0], 1, count - 1
    while len(row) < count:
        row.append(low)
        low += 1
        if len(row) < count:
            row.append(high)
            high -= 1
    return row


def task_order(tasks, index):
    shift = index % len(tasks)
    return [tasks[(position + shift) % len(tasks)] for position in williams_row(len(tasks))]


def half_tasks(people, tasks):
    """Which half of the tasks each person does: ``{task: [person index, ...]}``.

    Neighbouring tasks in benchmark order (BinFill/PickXtimes, ..., PatternLock/RouteStick) form eight
    pairs, and each person does one task of every pair, so two per suite. The choice for pair ``k`` is
    the parity of ``person & (8 + k)``. With 16 people every task then has 8 people, any two tasks of
    different pairs share exactly 4 of them, and person ``i + 8`` does exactly the tasks ``i`` does not.
    """
    if len(tasks) != 16 or people % 16:
        raise ValueError('Half the tasks per person needs 16 tasks and a multiple of 16 participants')
    chosen = {task: [] for task in tasks}
    for person in range(people):
        for pair in range(8):
            chosen[tasks[2*pair + bin(person & (8 + pair)).count('1') % 2]].append(person)
    return chosen


def deal(chosen):
    """Give everyone a different share number in each of their tasks: ``{(person, task): share}``.

    Shares run from 0 to (people per task) - 1. Within a task no two people get the same one, and
    across a person's tasks none repeats, so uneven shares even out. This is an edge coloring of a
    regular bipartite graph, built one perfect matching at a time (one always exists).
    """
    left = {task: list(people) for task, people in chosen.items()}
    shares = {}
    for share in range(max(len(people) for people in chosen.values())):
        owner = {}  # person -> task, in this matching

        def place(task, seen):
            for person in left[task]:
                if person not in seen:
                    seen.add(person)
                    if person not in owner or place(owner[person], seen):
                        owner[person] = task
                        return True
            return False

        for task in left:
            if left[task] and not place(task, set()):
                raise ValueError('Tasks and participants cannot be balanced')
        for person, task in owner.items():
            shares[(person, task)] = share
            left[task].remove(person)
    return shares


def build_blocks(participants, tasks, test_counts, practice_counts, *, all_tasks=False):
    """Split every test episode of every task between participants, each episode to exactly one person.

    By default each person does half of the tasks (``half_tasks``), with twice as many episodes in
    each. Someone with share ``r`` of a task done by ``n`` people gets its episodes ``e`` with
    ``e % n == r``. With 16 people and 50 episodes per task that is 6 or 7 per task and 50 per
    person, and because each person holds every share exactly once, everyone gets the same
    easy/medium/hard mix. ``all_tasks`` gives each person all the tasks, 3 or 4 episodes each.
    """
    count = len(participants)
    if all_tasks:
        shares = {(person, task): (person - offset) % count for offset, task in enumerate(tasks) for person in range(count)}
        sharing = dict.fromkeys(tasks, count)
    else:
        chosen = half_tasks(count, tasks)
        shares, sharing = deal(chosen), {task: len(people) for task, people in chosen.items()}
    plan = {}
    for index, user in enumerate(participants):
        blocks = []
        for task in task_order(tasks, index):
            if (index, task) not in shares:
                continue
            episodes = list(range(shares[(index, task)], test_counts[task], sharing[task]))
            practice = list(range(practice_counts[task]))
            blocks.append(dict(task=task, practice=practice, guided=guided_pool(task, practice), episodes=episodes))
        plan[user] = blocks
    return plan


def hash_password(password, salt=None, iterations=PBKDF2_ITERATIONS):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac('sha256', password.encode(), bytes.fromhex(salt), iterations).hex()
    return dict(salt=salt, iterations=iterations, hash=digest)


_DUMMY = hash_password('not-a-real-password')


def check_password(record, password):
    record = record or _DUMMY  # same work for unknown users
    digest = hashlib.pbkdf2_hmac('sha256', str(password).encode(), bytes.fromhex(record['salt']),
                                 record['iterations']).hex()
    return hmac.compare_digest(digest, record['hash']) and record is not _DUMMY


def write_json(path, data, private=False):
    path = Path(path)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(data, indent=2))
    if private:
        os.chmod(temp, 0o600)
    temp.replace(path)


def create_study(root, participants, tasks, test_counts, practice_counts, *, test_split='test',
                 practice_split='train', demo_replay=True, all_tasks=False):
    """Write the plan. Each participant's name is also their personal link, ``/<name>``."""
    root = Path(root)
    if (root/'study.json').exists():
        raise FileExistsError(f'{root/"study.json"} already exists; use a new root or add-participant')
    for user in participants:
        _check_name(user)
    if len(set(participants)) != len(participants):
        raise ValueError('Names must be unique')
    blocks = build_blocks(participants, tasks, test_counts, practice_counts, all_tasks=all_tasks)
    study = dict(schema=SCHEMA, created=utc_now(), test_split=test_split, practice_split=practice_split,
                 demo_replay=demo_replay, participants={user: dict(blocks=blocks[user]) for user in participants})
    root.mkdir(parents=True, exist_ok=True)
    write_json(root/'study.json', study)
    return study


def _check_name(name):
    if not name or set(name) - USERNAME_CHARS:
        raise ValueError(f'Names use lowercase letters, digits, "-" and "_": {name!r}')
    if name in RESERVED_NAMES:
        raise ValueError(f'{name!r} is used by the website; choose another name')


def set_admin(root, name, password):
    """Create or update a researcher account that sees statistics only (no plan, no rounds)."""
    root = Path(root)
    name, password = name.strip().lower(), password.strip()
    if not name or set(name) - USERNAME_CHARS:
        raise ValueError(f'Invalid admin name: {name!r}')
    if not password:
        raise ValueError('The admin password cannot be empty')
    if name in json.loads((root/'study.json').read_text())['participants']:
        raise ValueError(f'{name!r} is already a participant')
    path = root/'admins.json'
    admins = json.loads(path.read_text()) if path.exists() else {}
    admins[name] = hash_password(password)
    write_json(path, admins, private=True)


def reset_progress(root, user, force=False):
    """Archive a debug account's progress (``participants/.archive``) so it starts from scratch."""
    root = Path(root)
    entry = json.loads((root/'study.json').read_text())['participants'].get(user)
    if entry is None:
        raise KeyError(f'Unknown participant {user!r}')
    if not entry.get('debug') and not force:
        raise ValueError(f'{user!r} is a real participant; only debug accounts can be reset')
    folder = root/'participants'/user
    if not folder.exists():
        return None
    archive = root/'participants'/'.archive'/f'{user}-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}'
    archive.parent.mkdir(parents=True, exist_ok=True)
    folder.rename(archive)
    return archive


def add_participant(root, user, blocks, debug=False):
    """Add one person with the given task blocks to an existing study (restart the server after).

    A ``debug`` participant (e.g. ``sandbox``) plays like the others but is left out of all statistics.
    """
    root = Path(root)
    user = user.strip().lower()
    _check_name(user)
    study = json.loads((root/'study.json').read_text())
    if user in study['participants']:
        raise ValueError(f'{user!r} already exists')
    study['participants'][user] = dict(blocks=blocks, **({'debug': True} if debug else {}))
    write_json(root/'study.json', study)


def rename_participant(root, old, new):
    """Change a participant's name, and so their link; their plan and saved progress move along.

    Stop the server first: it reads the names once, at startup."""
    root = Path(root)
    old, new = old.strip().lower(), new.strip().lower()
    _check_name(new)
    study = json.loads((root/'study.json').read_text())
    if old not in study['participants']:
        raise KeyError(f'Unknown participant {old!r}')
    if new in study['participants'] or (root/'participants'/new).exists():
        raise ValueError(f'{new!r} already exists')
    study['participants'] = {new if user == old else user: entry for user, entry in study['participants'].items()}
    folder = root/'participants'/old
    if folder.exists():
        progress = json.loads((folder/'progress.json').read_text())
        write_json(folder/'progress.json', dict(progress, user=new))
        folder.rename(root/'participants'/new)
    write_json(root/'study.json', study)


def _step(blocks, index, kind, episode, attempts, split, **extra):
    block = blocks[index]
    tries = sum(1 for item in attempts if item['block'] == index and item['kind'] == kind
                and (kind != 'test' or item['episode'] == episode))
    return dict(kind=kind, block=index, blocks=len(blocks), task=block['task'], episode=episode,
                split=split, rounds=len(block['episodes']), attempt=tries + 1, **extra)


def block_step(blocks, attempts, index, *, practice_split='train', test_split='test'):
    """The next step inside one task block, or None when that block is finished.

    Guided and practice rounds must each succeed; every retry moves to another training episode
    (the practice round starts one episode after the guided one, so it is not the same scene).
    """
    block = blocks[index]
    if not block['episodes']:
        return None  # more participants than test episodes for this task
    mine = [item for item in attempts if item['block'] == index]
    practice = block['practice']
    guided = block.get('guided') or guided_pool(block['task'], practice)  # verified for hint-following
    for offset, kind in enumerate(TRAINING_KINDS):
        tries = [item for item in mine if item['kind'] == kind]
        if not any(item['outcome'] == 'success' for item in tries):
            episodes = guided if kind == 'guided' else practice
            episode = episodes[(len(tries) + offset) % len(episodes)]
            return _step(blocks, index, kind, episode, attempts, practice_split, round=0)
    for number, episode in enumerate(block['episodes'], 1):
        if not any(item['kind'] == 'test' and item['episode'] == episode and item['outcome'] in FINISHED
                   for item in mine):
            return _step(blocks, index, 'test', episode, attempts, test_split, round=number)
    return None


def open_block(blocks, attempts, **splits):
    """The task a participant has started but not finished (they must finish it first), or None."""
    for index in dict.fromkeys(item['block'] for item in attempts):
        if block_step(blocks, attempts, index, **splits) is not None:
            return index
    return None


def remaining_blocks(blocks, attempts, **splits):
    return [index for index in range(len(blocks)) if block_step(blocks, attempts, index, **splits) is not None]


def next_step(blocks, attempts, *, practice_split='train', test_split='test', block=None):
    """The single next thing a participant does.

    Participants choose which task to do, but a started task must be finished first: while one is
    open, its next step is returned (and choosing another raises). With no open task the step of the
    chosen ``block`` is returned, or None (nothing chosen yet, or everything is finished).
    """
    splits = dict(practice_split=practice_split, test_split=test_split)
    current = open_block(blocks, attempts, **splits)
    if current is not None:
        if block is not None and block != current:
            raise ValueError(f'Finish {blocks[current]["task"]} first.')
        return block_step(blocks, attempts, current, **splits)
    if block is None:
        return None
    if type(block) is not int or not 0 <= block < len(blocks):
        raise ValueError('Unknown task')
    step = block_step(blocks, attempts, block, **splits)
    if step is None:
        raise ValueError(f'{blocks[block]["task"]} is already finished.')
    return step


class Study:
    """Thread-safe access to the plan and progress files of one study root."""

    def __init__(self, root):
        self.root = Path(root)
        self.config = json.loads((self.root/'study.json').read_text())
        if self.config.get('schema') != SCHEMA:
            raise ValueError(f'{self.root/"study.json"} is not a {SCHEMA} plan')
        self._locks = {user: threading.RLock() for user in self.config['participants']}

    @property
    def users(self):
        return list(self.config['participants'])

    def participant(self, name):
        """The participant a link belongs to (case-insensitive), or None."""
        name = str(name).strip().lower()
        return name if name in self._locks else None

    def authenticate_admin(self, password):
        """The admin whose password this is, or None."""
        path = self.root/'admins.json'
        admins = json.loads(path.read_text()) if path.exists() else {}
        password = str(password).strip()
        matches = [name for name, record in admins.items() if check_password(record, password)]
        return matches[0] if matches else None

    def is_debug(self, user):
        return bool(self.config['participants'][user].get('debug'))

    def lock(self, user):
        return self._locks[user]

    def blocks(self, user):
        return self.config['participants'][user]['blocks']

    def folder(self, user):
        return self.root/'participants'/user

    def progress(self, user):
        path = self.folder(user)/'progress.json'
        if path.exists():
            return json.loads(path.read_text())
        return dict(user=user, intro_done=False, attempts=[])

    def save(self, user, progress):
        self.folder(user).mkdir(parents=True, exist_ok=True)
        write_json(self.folder(user)/'progress.json', progress)

    def mark_interrupted(self):
        """At startup: attempts left open by a previous server process cannot be resumed."""
        for user in self.users:
            with self.lock(user):
                progress = self.progress(user)
                stale = [item for item in progress['attempts'] if item['outcome'] is None]
                for item in stale:
                    item.update(outcome='interrupted', ended=utc_now())
                if stale:
                    self.save(user, progress)

    def _splits(self):
        return dict(practice_split=self.config['practice_split'], test_split=self.config['test_split'])

    def next_step(self, user, block=None):
        """The open task's next step; with ``block``, start that task if none is open."""
        return next_step(self.blocks(user), self.progress(user)['attempts'], block=block, **self._splits())

    def choices(self, user):
        """First steps of the tasks a participant may choose now: none while a task is open."""
        blocks, attempts = self.blocks(user), self.progress(user)['attempts']
        if open_block(blocks, attempts, **self._splits()) is not None:
            return []
        return [block_step(blocks, attempts, index, **self._splits())
                for index in remaining_blocks(blocks, attempts, **self._splits())]

    def finished(self, user):
        return not remaining_blocks(self.blocks(user), self.progress(user)['attempts'], **self._splits())

    def set_intro_done(self, user):
        with self.lock(user):
            progress = self.progress(user)
            progress['intro_done'] = True
            self.save(user, progress)

    def begin(self, user, step):
        with self.lock(user):
            progress = self.progress(user)
            block = step['block']
            name = f'{step["kind"]}-{step["episode"]}-try{step["attempt"]}'
            relative, copy = Path(f'{block + 1:02d}-{step["task"]}')/name, 1
            while (self.folder(user)/relative).exists():  # left by a round that failed to start
                copy += 1
                relative = relative.with_name(f'{name}-{copy}')
            attempt = dict(id=str(relative), kind=step['kind'], block=block, task=step['task'], split=step['split'],
                           episode=step['episode'], round=step['round'], attempt=step['attempt'],
                           started=utc_now(), ended=None, outcome=None, commands=0, control_step=0)
            progress['attempts'].append(attempt)
            self.save(user, progress)
            return attempt, self.folder(user)/relative

    def discard(self, user, attempt_id):
        """Forget an attempt whose round never reached the participant (setup failed)."""
        with self.lock(user):
            progress = self.progress(user)
            kept = [item for item in progress['attempts'] if not (item['id'] == attempt_id and item['outcome'] is None)]
            if len(kept) != len(progress['attempts']):
                progress['attempts'] = kept
                self.save(user, progress)

    def finish(self, user, attempt_id, outcome, **summary):
        with self.lock(user):
            progress = self.progress(user)
            for attempt in progress['attempts']:
                if attempt['id'] == attempt_id:
                    if attempt['outcome'] is None:
                        attempt.update(summary, outcome=outcome, ended=utc_now())
                        self.save(user, progress)
                    return attempt
            raise KeyError(attempt_id)

    def overview(self, user):
        attempts = self.progress(user)['attempts']
        blocks = []
        for index, block in enumerate(self.blocks(user)):
            mine = [item for item in attempts if item['block'] == index and item['outcome'] in FINISHED]
            tests = [item for item in mine if item['kind'] == 'test']
            passed = {kind: any(item['kind'] == kind and item['outcome'] == 'success' for item in mine)
                      for kind in TRAINING_KINDS}
            suite, order = task_suite(block['task'])
            blocks.append(dict(task=block['task'], suite=suite, order=order, rounds=len(block['episodes']), **passed,
                               practiced=all(passed.values()),
                               finished=len({item['episode'] for item in tests}),
                               successes=sum(item['outcome'] == 'success' for item in tests)))
        return dict(blocks=blocks, total_rounds=sum(block['rounds'] for block in blocks),
                    finished_rounds=sum(block['finished'] for block in blocks))
