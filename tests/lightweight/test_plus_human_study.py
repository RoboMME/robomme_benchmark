"""Human-study website: plan, accounts, flow and participant boundary (no physics)."""

import collections
import json
import threading
import time
from http.cookiejar import CookieJar
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import HTTPCookieProcessor, Request, build_opener

import numpy as np
import pytest

from scripts.plus_subgoals.human_study import plan, server, workers
from scripts.plus_subgoals.human_study.episode import EpisodeRunner

TASKS = ['BinFill', 'PickXtimes', 'SwingXtimes', 'StopCube', 'VideoUnmask', 'VideoUnmaskSwap', 'ButtonUnmask',
         'ButtonUnmaskSwap', 'PickHighlight', 'VideoRepick', 'VideoPlaceButton', 'VideoPlaceOrder', 'MoveCube',
         'InsertPeg', 'PatternLock', 'RouteStick']
USERS = [f'p{index:02d}' for index in range(1, 17)]
TEST_COUNTS = {task: 50 for task in TASKS}
PRACTICE_COUNTS = {task: 5 if task == 'MoveCube' else 3 for task in TASKS}


def test_sixteen_people_cover_the_test_split_once_with_equal_difficulty():
    blocks = plan.build_blocks(USERS, TASKS, TEST_COUNTS, PRACTICE_COUNTS, all_tasks=True)
    level = lambda episode: 'easy' if episode < 10 else 'medium' if episode < 25 else 'hard'  # noqa: E731
    for user in USERS:
        mine = blocks[user]
        assert sorted(block['task'] for block in mine) == sorted(TASKS)
        assert sum(len(block['episodes']) for block in mine) == 50
        assert sorted(len(block['episodes']) for block in mine) == [3] * 14 + [4] * 2
        assert collections.Counter(level(e) for block in mine for e in block['episodes']) == {'easy': 10, 'medium': 15, 'hard': 25}
        assert all(block['practice'] == list(range(PRACTICE_COUNTS[block['task']])) for block in mine)
    for task in TASKS:
        assigned = sorted(e for user in USERS for block in blocks[user] if block['task'] == task for e in block['episodes'])
        assert assigned == list(range(50))
    positions = collections.defaultdict(set)
    pairs = collections.Counter()
    for user in USERS:
        order = [block['task'] for block in blocks[user]]
        for index, task in enumerate(order):
            positions[task].add(index)
        pairs.update(zip(order, order[1:]))
    assert all(len(seen) == 16 for seen in positions.values())  # Latin square
    assert max(pairs.values()) == 1  # Williams design: every ordered transition at most once


def test_eight_tasks_each_split_the_test_episodes_without_overlap():
    blocks = plan.build_blocks(USERS, TASKS, TEST_COUNTS, PRACTICE_COUNTS)
    level = lambda episode: 'easy' if episode < 10 else 'medium' if episode < 25 else 'hard'  # noqa: E731
    doing = {user: {block['task'] for block in blocks[user]} for user in USERS}
    for user in USERS:
        assert len(blocks[user]) == 8
        assert all(len(doing[user] & set(TASKS[start:start + 4])) == 2 for start in range(0, 16, 4))  # two per suite
        assert sorted(len(block['episodes']) for block in blocks[user]) == [6] * 6 + [7] * 2  # 50 in total
        assert collections.Counter(level(e) for block in blocks[user] for e in block['episodes']) == {
            'easy': 10, 'medium': 15, 'hard': 25}
    for task in TASKS:
        assert sum(task in tasks for tasks in doing.values()) == 8
        assigned = [e for user in USERS for block in blocks[user] if block['task'] == task for e in block['episodes']]
        assert sorted(assigned) == list(range(50))  # every episode goes to exactly one person
        for other in TASKS:
            shared = sum({task, other} <= tasks for tasks in doing.values())
            assert shared == (8 if other == task else 0 if TASKS.index(other) // 2 == TASKS.index(task) // 2 else 4)
    assert all(doing[USERS[i]].isdisjoint(doing[USERS[i + 8]]) for i in range(8))
    with pytest.raises(ValueError, match='multiple of 16'):
        plan.build_blocks(USERS[:10], TASKS, TEST_COUNTS, PRACTICE_COUNTS)


def attempt(kind, block, episode, outcome):
    return dict(kind=kind, block=block, episode=episode, outcome=outcome)


def test_guided_then_practice_must_succeed_before_tests():
    blocks = [dict(task='PickXtimes', practice=[0, 1, 2], episodes=[4, 20]), dict(task='StopCube', practice=[0], episodes=[7])]
    assert plan.next_step(blocks, []) is None  # nothing chosen yet
    assert plan.remaining_blocks(blocks, []) == [0, 1]
    step = plan.next_step(blocks, [], block=0)
    assert (step['kind'], step['task'], step['episode'], step['split'], step['attempt']) == ('guided', 'PickXtimes', 0, 'train', 1)
    history = [attempt('guided', 0, 0, 'fail')]
    with pytest.raises(ValueError, match='Finish PickXtimes first'):  # a started task must be finished first
        plan.next_step(blocks, history, block=1)
    step = plan.next_step(blocks, history)  # failed guided rounds repeat, in a new scene
    assert (step['kind'], step['episode'], step['attempt']) == ('guided', 1, 2)
    history += [attempt('guided', 0, 1, 'interrupted'), attempt('guided', 0, 2, 'success')]
    step = plan.next_step(blocks, history)
    assert (step['kind'], step['episode'], step['split']) == ('practice', 1, 'train')  # starts one scene later
    history += [attempt('practice', 0, 1, 'timeout')]
    assert (plan.next_step(blocks, history)['kind'], plan.next_step(blocks, history)['episode']) == ('practice', 2)
    history += [attempt('practice', 0, 2, 'success')]
    step = plan.next_step(blocks, history)
    assert (step['kind'], step['episode'], step['round'], step['rounds'], step['split']) == ('test', 4, 1, 2, 'test')
    history.append(attempt('test', 0, 4, 'interrupted'))
    assert plan.next_step(blocks, history)['attempt'] == 2  # same held-out episode, second try
    history += [attempt('test', 0, 4, 'fail'), attempt('test', 0, 20, 'gave_up')]
    assert plan.next_step(blocks, history) is None and plan.remaining_blocks(blocks, history) == [1]  # choose again
    with pytest.raises(ValueError, match='already finished'):
        plan.next_step(blocks, history, block=0)
    assert plan.next_step(blocks, history, block=1)['task'] == 'StopCube'
    history += [attempt('guided', 1, 0, 'success'), attempt('practice', 1, 0, 'success'), attempt('test', 1, 7, 'timeout')]
    assert plan.next_step(blocks, history) is None and plan.remaining_blocks(blocks, history) == []


def small_study(root, users, tasks=('StopCube',), tests=2):
    return plan.create_study(root, users, list(tasks), dict.fromkeys(tasks, tests), dict.fromkeys(tasks, 3), all_tasks=True)


def test_names_are_the_links(tmp_path):
    small_study(tmp_path, ['alice', 'bob'])
    study = plan.Study(tmp_path)
    assert study.participant('Alice') == 'alice' and study.participant('carol') is None
    assert study.blocks('alice') != study.blocks('bob')
    assert sorted(path.name for path in tmp_path.iterdir()) == ['study.json']  # no accounts or passwords
    with pytest.raises(FileExistsError):
        small_study(tmp_path, ['alice'])
    for name in ('admin', 'api', 'media', 'a b', '../x', ''):
        with pytest.raises(ValueError):
            small_study(tmp_path/'other', [name])
    assert not (tmp_path/'other').exists()


def test_rename_keeps_the_plan_and_progress(tmp_path):
    small_study(tmp_path, ['p01', 'p02'])
    study = plan.Study(tmp_path)
    blocks = study.blocks('p01')
    record, _ = study.begin('p01', study.next_step('p01', block=0))
    study.finish('p01', record['id'], 'success')
    plan.rename_participant(tmp_path, 'p01', 'Alice')
    renamed = plan.Study(tmp_path)
    assert renamed.users == ['alice', 'p02'] and renamed.blocks('alice') == blocks
    assert renamed.progress('alice')['user'] == 'alice' and renamed.next_step('alice')['kind'] == 'practice'
    with pytest.raises(ValueError, match='already exists'):
        plan.rename_participant(tmp_path, 'alice', 'p02')
    with pytest.raises(KeyError):
        plan.rename_participant(tmp_path, 'nobody', 'x')


# ---------------------------------------------------------------- fake simulator

class FakeEnv:
    """Stands in for the multi_choice env; its info carries a private field that must not leak."""

    def __init__(self, status='success', gate=None, demo_frames=3):
        self.unwrapped = SimpleNamespace(control_freq=20)
        self.status, self.gate, self.demo_frames = status, gate, demo_frames
        self.image = np.zeros((16, 16, 3), dtype=np.uint8)
        self.closed = False
        self.steps = 0

    def observation(self, frames):
        return {f'{view}_rgb_list': [self.image] * frames for view in ('front', 'wrist')}

    def info(self, **extra):
        label = dict(simple='pick up the cube', grounded='PRIVATE-ORACLE', targets=[{'front': [3, 4], 'wrist': None}])
        return dict(task_goal=['pick up the cube twice'], dual_subgoals={'online': label},
                    remaining_steps=100 - 16*self.steps, execution_control_steps=16*self.steps, **extra)

    def reset(self):
        return self.observation(self.demo_frames), self.info()

    def get_wrapper_attr(self, name):
        assert name == 'study_target_lock'

        def lock(action):
            if action.get('points'):
                if {view: point for view, point in action['points'].items() if point} != {'front': [3, 4]}:
                    raise ValueError('Select a visible, applicable object within 8 pixels in the front image')
                return SimpleNamespace(matched_points={'front': [3, 5]}, segment_ids=[7],
                                       masks={'front': np.pad(np.ones((2, 2), bool), 6)})
            return None
        return lock

    def step(self, action):
        if self.gate is not None:
            assert self.gate.wait(30), 'test never released the move'
        self.steps += 1
        finished = action['choice'] == 'press'
        status = self.status if finished else 'ongoing'
        return self.observation(4), 0, finished and status != 'timeout', status == 'timeout', self.info(status=status)

    def close(self):
        self.closed = True


class InlineWorker:
    def __init__(self, envs):
        self.envs, self.runner, self.lock, self.used, self.crash = envs, None, threading.Lock(), time.monotonic(), False

    def alive(self):
        return True

    def call(self, method, timeout=None, **arguments):
        with self.lock:
            if self.crash:
                raise workers.WorkerError('boom')
            if method == 'start':
                env = self.envs.pop(0)
                def make(episode, **options):
                    self.options = options
                    return env
                builder = lambda *args, **kwargs: SimpleNamespace(  # noqa: E731
                    make_env_for_episode=make, episode_variant=lambda episode: None)
                self.runner = EpisodeRunner(builder=builder, **arguments)
                return self.runner.start()
            if method == 'close':
                return self.runner.close()
            if method == 'warm':
                return True
            return getattr(self.runner, method)(**arguments)

    def stop(self):
        pass


@pytest.fixture
def site(tmp_path, monkeypatch):
    plan.create_study(tmp_path, ['p01', 'p02'], ['PickXtimes', 'StopCube'],
                      {'PickXtimes': 4, 'StopCube': 2}, {'PickXtimes': 3, 'StopCube': 3}, all_tasks=True)
    envs = []
    made = []

    def factory():
        made.append(InlineWorker(envs))
        return made[-1]

    app = server.StudyApp(plan.Study(tmp_path), workers.WorkerPool(factory=factory, limit=4))
    httpd = server.make_server(app, port=0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{httpd.server_port}'

    class Client:
        """A browser tab: ``name`` is the link it has open ('admin' for the statistics page)."""

        def __init__(self, name):
            self.api = '/api/admin' if name == 'admin' else f'/api/u/{name}'
            self.jar = CookieJar()
            self.opener = build_opener(HTTPCookieProcessor(self.jar))

        def get(self, path):
            with self.opener.open(base + self.path(path)) as response:
                return response.read(), response.headers

        def post(self, path, body=None, headers=None):
            request = Request(base + self.path(path), data=json.dumps(body or {}).encode(), method='POST',
                              headers={'Content-Type': 'application/json', **(headers or {})})
            with self.opener.open(request) as response:
                return json.loads(response.read()), response.headers

        def path(self, path):
            return self.api + path[4:] if path.startswith('/api/') else path

    yield SimpleNamespace(app=app, base=base, envs=envs, workers=made, client=Client, root=tmp_path)
    httpd.shutdown()
    httpd.server_close()
    app.close()


def count_frames(data, path):
    import shutil
    import subprocess
    if shutil.which('ffprobe') is None:
        pytest.skip('ffprobe is not installed')
    path.write_bytes(data)
    return int(subprocess.check_output(['ffprobe', '-v', 'error', '-count_frames', '-select_streams', 'v:0', '-show_entries',
                                        'stream=nb_read_frames', '-of', 'csv=p=0', str(path)]).strip())


def status_of(call):
    with pytest.raises(HTTPError) as error:
        call()
    return error.value.code, error.value


def test_link_flow_practice_then_held_out_round(site):
    guest = site.client('P01')  # links ignore case
    for page in ('/', '/p01', '/p01/', '/admin'):
        assert b'Robot Memory Study' in guest.get(page)[0]
    nobody = site.client('nobody')
    assert status_of(lambda: nobody.get('/nobody'))[0] == 404
    assert status_of(lambda: nobody.get('/api/me'))[0] == 404
    assert status_of(lambda: nobody.post('/api/start', {'block': 0}))[0] == 404
    data, headers = guest.get('/api/me')
    me = json.loads(data)
    assert me['user'] == 'p01' and headers['Set-Cookie'] is None  # the link is all it takes
    assert me['next'] is None and not me['finished'] and len(me['choices']) == 2 and me['intro_done'] is False
    first = next(step for step in me['choices'] if step['task'] == 'PickXtimes')
    assert first['kind'] == 'guided' and first['split'] == 'train'
    assert first['card']['actions'][0]['label'] == 'Pick up the cube'
    assert [block['title'] for block in me['overview']['blocks']][0] in ('PickXtimes', 'StopCube')
    assert first['card']['title'] == first['task']

    assert status_of(lambda: guest.post('/api/start'))[0] == 400  # a task must be chosen first
    site.envs.append(FakeEnv())
    me, _ = guest.post('/api/start', {'block': first['block']})
    state = me['active']['state']
    assert me['choices'] == []  # no switching while a task is open
    assert state['turn'] == 0 and state['has_demo'] and state['time'] == {'remaining': 100, 'limit': 100}
    assert state['timeline']['segments'] == [dict(kind='demo', turn=0, start=0, frames=3)]
    assert 'PRIVATE-ORACLE' not in json.dumps(me) and 'dual_subgoals' not in state
    # the guided round on the training split carries a hint: the action, a box on the object, and a message
    assert site.workers[0].options == {'include_dual_subgoals': True}
    hint = state['hint']
    assert hint['choice'] == 'pick' and hint['subgoal'] == 'Pick up the cube' and hint['boxes']['front'] == [3, 3, 10, 10]
    assert '“Pick up the cube”' in hint['text']
    demo = state['timeline']['url']
    assert guest.get(demo)[1]['Content-Type'] == 'video/mp4'
    assert status_of(lambda: guest.get(demo.replace(me['active']['id'], '0' * 32)))[0] == 404  # media needs the round's token
    reopened = json.loads(site.client('p01').get('/api/me')[0])  # closed the browser, opened the link again
    assert reopened['active']['id'] == me['active']['id'] and reopened['active']['state'] == state
    assert json.loads(site.client('p02').get('/api/me')[0])['active'] is None

    preview, _ = guest.post('/api/preview', {'turn': 0, 'action': {'choice': 'pick', 'points': {'front': [3, 4]}}})
    assert preview['views']['front']['point'] == [3, 5] and preview['views']['front']['outlines']
    code, error = status_of(lambda: guest.post('/api/preview', {'turn': 0, 'action': {'choice': 'pick', 'points': {'front': [0, 0]}}}))
    assert code == 400 and 'Select a visible' in json.loads(error.read())['error']
    assert status_of(lambda: guest.post('/api/step', {'turn': 3, 'action': {'choice': 'wait'}}))[0] == 400  # stale page
    assert site.envs == [] and site.workers[0].runner.env.steps == 0

    me, _ = guest.post('/api/step', {'turn': 0, 'action': {'choice': 'pick', 'points': {'front': [3, 4]}}})
    move = me['active']['state']['history'][0]
    assert (move['choice'], move['label'], move['points'], move['matched_points']) == (
        'pick', 'pick up the cube', {'front': [3, 4]}, {'front': [3, 5]})
    assert guest.get(move['clip'])[0]
    timeline = me['active']['state']['timeline']
    assert [(piece['kind'], piece['start'], piece['frames']) for piece in timeline['segments']] == [('demo', 0, 3), ('action', 3, 4)]
    assert timeline['frames'] == 7 and timeline['url'].endswith('/timeline-1.mp4')
    assert count_frames(guest.get(timeline['url'])[0], site.root/'timeline-check.mp4') == 7  # one joined file
    assert status_of(lambda: guest.post('/api/leave', {'turn': 1}))[0] == 400  # training rounds cannot be ended early
    me, _ = guest.post('/api/step', {'turn': 1, 'action': {'choice': 'press', 'points': {'front': [3, 4]}}})
    assert me['active']['result'] == 'success' and me['next']['kind'] == 'practice'
    block = me['overview']['blocks'][me['next']['block']]
    assert (block['guided'], block['practice']) == (True, False) and me['active']['state']['failure_reason'] is None
    assert guest.get(move['clip'])[0]  # history stays watchable on the result screen
    progress = json.loads((site.root/'participants/p01/progress.json').read_text())
    guided = progress['attempts'][0]
    assert (guided['kind'], guided['outcome'], guided['commands']) == ('guided', 'success', 2)
    assert (site.root/'participants/p01'/guided['id']/'events.jsonl').exists()

    me, _ = guest.post('/api/continue')
    assert me['active'] is None
    site.envs.append(FakeEnv(status='success'))  # the practice round: training split, no hints
    me, _ = guest.post('/api/start')
    assert me['active']['step']['kind'] == 'practice' and me['active']['state']['hint'] is None
    assert site.workers[0].options == {}
    me, _ = guest.post('/api/step', {'turn': 0, 'action': {'choice': 'press', 'points': {'front': [3, 4]}}})
    assert me['active']['result'] == 'success' and me['next']['kind'] == 'test'
    me, _ = guest.post('/api/continue')
    other = 1 - first['block']
    code, error = status_of(lambda: guest.post('/api/start', {'block': other}))
    assert code == 400 and 'Finish PickXtimes first' in json.loads(error.read())['error']
    code, error = status_of(lambda: guest.post('/api/start'))
    assert code == 400 and 'introduction' in json.loads(error.read())['error']
    guest.post('/api/intro')
    site.envs.append(FakeEnv(status='fail', demo_frames=1))
    me, _ = guest.post('/api/start')
    assert me['active']['step']['kind'] == 'test' and me['active']['state']['timeline'] is None
    assert len(me['active']['id']) == 32
    assert me['active']['state']['hint'] is None and site.workers[0].options == {}  # no oracle on held-out rounds
    assert 'PRIVATE-ORACLE' not in json.dumps(me)
    assert me['active']['step']['split'] == 'test'
    me, _ = guest.post('/api/leave', {'turn': 0})
    assert me['active']['result'] == 'gave_up' and me['next']['round'] == 2

    assert status_of(lambda: guest.post('/api/continue', headers={'Origin': 'http://evil.example'}))[0] == 403


def test_long_moves_poll_and_crashes_restart_the_round(site, monkeypatch):
    monkeypatch.setattr(server, 'WAIT_SECONDS', 0.05)
    client = site.client('p02')
    gate = threading.Event()  # the fake robot move runs until the test releases it
    site.envs.append(FakeEnv(gate=gate))
    me, _ = client.post('/api/start', {'block': 0})
    for _ in range(200):  # setup may outlast the shortened wait, exactly like a slow real reset
        if not me.get('pending'):
            break
        me, _ = client.post('/api/wait')
    assert me['active']['state']['turn'] == 0
    first, _ = client.post('/api/step', {'turn': 0, 'action': {'choice': 'wait'}})
    assert first == {'pending': True}
    assert status_of(lambda: client.post('/api/step', {'turn': 0, 'action': {'choice': 'wait'}}))[0] == 409
    assert client.post('/api/wait')[0] == {'pending': True}
    code, error = status_of(lambda: client.post('/api/leave', {'turn': 0}))
    assert code == 409 and 'busy' in json.loads(error.read())['error']
    gate.set()
    for _ in range(200):
        result, _ = client.post('/api/wait')
        if not result.get('pending'):
            break
    assert result['active']['state']['turn'] == 1 and site.workers[0].runner.env.steps == 1

    site.workers[0].crash = True
    code, error = status_of(lambda: client.post('/api/preview', {'turn': 1, 'action': {'choice': 'pick', 'points': {'front': [3, 4]}}}))
    assert code == 500 and json.loads(error.read())['crashed']
    me, _ = client.get('/api/me')[0], None
    me = json.loads(me)
    assert me['active'] is None and me['next']['kind'] == 'guided' and me['next']['attempt'] == 2
    outcomes = [item['outcome'] for item in json.loads((site.root/'participants/p02/progress.json').read_text())['attempts']]
    assert outcomes == ['interrupted']


def test_a_round_that_fails_to_start_is_not_an_attempt(site):
    client = site.client('p01')
    code, error = status_of(lambda: client.post('/api/start', {'block': 0}))  # no fake env queued: setup fails
    assert code == 500 and 'could not be set up' in json.loads(error.read())['error']
    me = json.loads(client.get('/api/me')[0])
    assert me['active'] is None and me['next'] is None and me['choices'][0]['attempt'] == 1
    assert json.loads((site.root/'participants/p01/progress.json').read_text())['attempts'] == []
    leftover = site.root/'participants/p01'/'01-PickXtimes'/'guided-0-try1'
    leftover.mkdir(parents=True, exist_ok=True)  # as if the failed setup had written files
    site.envs.append(FakeEnv())
    me, _ = client.post('/api/start', {'block': 0})
    assert me['active']['state']['turn'] == 0
    attempt_id = json.loads((site.root/'participants/p01/progress.json').read_text())['attempts'][0]['id']
    assert attempt_id == '01-PickXtimes/guided-0-try1-2'


def test_admin_sees_statistics_only_and_participants_cannot(site):
    plan.set_admin(site.root, 'admin', 'admin')
    with pytest.raises(ValueError, match='already a participant'):
        plan.set_admin(site.root, 'p01', 'whatever')
    person = site.client('p01')
    site.envs.append(FakeEnv(status='success'))
    person.post('/api/start', {'block': 0})
    person.post('/api/step', {'turn': 0, 'action': {'choice': 'press', 'points': {'front': [3, 4]}}})
    person.post('/api/continue')
    person.post('/api/intro')
    site.envs.append(FakeEnv(status='success'))
    person.post('/api/start')
    person.post('/api/step', {'turn': 0, 'action': {'choice': 'press', 'points': {'front': [3, 4]}}})
    person.post('/api/continue')
    site.envs.append(FakeEnv(status='timeout'))
    person.post('/api/start')
    person.post('/api/step', {'turn': 0, 'action': {'choice': 'press', 'points': {'front': [3, 4]}}})
    assert status_of(lambda: site.client('admin').get('/api/stats'))[0] == 401

    admin = site.client('admin')
    assert status_of(lambda: admin.post('/api/login', {'password': 'wrong'}))[0] == 401
    me, headers = admin.post('/api/login', {'password': 'admin'})
    assert 'HttpOnly' in headers['Set-Cookie'] and 'SameSite=Strict' in headers['Set-Cookie']
    assert me == {'admin': True, 'user': 'admin'}
    assert json.loads(admin.get('/api/me')[0]) == me
    assert len(site.workers) == 1  # an admin login never starts a simulator
    for path in ('/api/start', '/api/intro', '/api/continue'):
        assert status_of(lambda: admin.post(path))[0] == 404
    stats = json.loads(admin.get('/api/stats')[0])
    totals = stats['totals']
    assert (totals['participants'], totals['planned'], totals['done'], totals['success'], totals['practice']) == (2, 6, 1, 0, 2)
    tasks = {row['task']: row for row in stats['tasks']}
    first = next(block['task'] for block in plan.Study(site.root).blocks('p01'))
    assert tasks[first]['timeout'] == 1 and tasks[first]['done'] == 1 and tasks[first]['levels'][0]['done'] == 1
    assert tasks[first]['levels'][0]['level'] in ('easy', 'medium', 'hard')
    people = {row['user']: row for row in stats['people']}
    assert people['p01']['done'] == 1 and people['p02']['state'] == 'not started'
    assert [(item['kind'], item['outcome']) for item in stats['recent']] == [('test', 'timeout'), ('practice', 'success'),
                                                                             ('guided', 'success')]
    assert 'PRIVATE-ORACLE' not in json.dumps(stats)
    admin.post('/api/logout')
    assert status_of(lambda: admin.get('/api/stats'))[0] == 401


def test_people_play_at_the_same_time_without_waiting(site, monkeypatch):
    monkeypatch.setattr(server, 'WAIT_SECONDS', 0.05)
    slow, fast = site.client('p01'), site.client('p02')

    def settle(client, me):
        while me.get('pending'):
            me, _ = client.post('/api/wait')
        return me

    gate = threading.Event()  # p01's robot keeps moving until the test releases it
    site.envs.append(FakeEnv(gate=gate))
    settle(slow, slow.post('/api/start', {'block': 0})[0])
    assert slow.post('/api/step', {'turn': 0, 'action': {'choice': 'wait'}})[0] == {'pending': True}
    site.envs.append(FakeEnv())
    settle(fast, fast.post('/api/start', {'block': 0})[0])
    me = settle(fast, fast.post('/api/step', {'turn': 0, 'action': {'choice': 'press', 'points': {'front': [3, 4]}}})[0])
    assert me['active']['result'] == 'success'  # p02 finished a round while p01's move was still running
    assert slow.post('/api/wait')[0] == {'pending': True}
    gate.set()
    assert settle(slow, slow.post('/api/wait')[0])['active']['state']['turn'] == 1
    saved = {user: json.loads((site.root/'participants'/user/'progress.json').read_text())['attempts'] for user in ('p01', 'p02')}
    assert [item['outcome'] for item in saved['p01']] == [None] and [item['outcome'] for item in saved['p02']] == ['success']


def test_debug_account_is_excluded_from_statistics_and_resettable(tmp_path):
    small_study(tmp_path, ['p01'])
    blocks = plan.Study(tmp_path).blocks('p01')
    plan.add_participant(tmp_path, 'Sandbox', blocks, debug=True)
    with pytest.raises(ValueError, match='already exists'):
        plan.add_participant(tmp_path, 'p01', blocks)
    envs = []
    app = server.StudyApp(plan.Study(tmp_path), workers.WorkerPool(factory=lambda: InlineWorker(envs), limit=4))
    try:
        envs.append(FakeEnv(status='success'))
        app.start('sandbox', block=0)
        app.step('sandbox', 0, {'choice': 'press', 'points': {'front': [3, 4]}})
        stats = app.statistics()
        assert stats['totals']['participants'] == 1 and stats['totals']['practice'] == 0
        people = {row['user']: row for row in stats['people']}
        assert people['sandbox']['debug'] and people['sandbox']['practice'] == 1 and not people['p01']['debug']
        assert stats['recent'][0]['debug']
        with pytest.raises(ValueError, match='Only debug accounts'):
            app.reset_debug('p01')
        app.reset_debug('sandbox')
        assert app.study.progress('sandbox') == dict(user='sandbox', intro_done=False, attempts=[])
        assert app.active.get('sandbox') is None and list((tmp_path/'participants'/'.archive').iterdir())
        assert app.study.next_step('sandbox') is None and app.study.choices('sandbox')[0]['kind'] == 'guided'
    finally:
        app.close()


def test_housekeeping_expires_admin_sessions_and_keeps_live_ones(site):
    plan.set_admin(site.root, 'admin', 'admin')
    admin = site.client('admin')
    admin.post('/api/login', {'password': 'admin'})
    site.app.sessions['stale'] = ['admin', 0.0]
    site.app.housekeeping()  # runs every minute in the server
    assert 'stale' not in site.app.sessions and json.loads(admin.get('/api/me')[0])['user'] == 'admin'


def test_admin_login_rate_limit(site):
    plan.set_admin(site.root, 'admin', 'admin')
    admin = site.client('admin')
    for _ in range(server.LOGIN_LIMIT):
        assert status_of(lambda: admin.post('/api/login', {'password': 'nope'}))[0] == 401
    assert status_of(lambda: admin.post('/api/login', {'password': 'admin'}))[0] == 429


def test_restart_marks_open_rounds_interrupted(tmp_path):
    small_study(tmp_path, ['p01'])
    study = plan.Study(tmp_path)
    attempt_record, _ = study.begin('p01', study.next_step('p01', block=0))
    plan.Study(tmp_path).mark_interrupted()
    progress = plan.Study(tmp_path).progress('p01')
    assert progress['attempts'][0]['outcome'] == 'interrupted'
    assert plan.Study(tmp_path).next_step('p01')['attempt'] == 2


def test_process_worker_reports_invalid_requests_and_survives():
    import multiprocessing
    worker = workers.ProcessWorker(multiprocessing.get_context('spawn'))
    try:
        with pytest.raises(ValueError, match='No active round'):
            worker.call('step', timeout=120, turn=0, action={})
        with pytest.raises(ValueError, match='Unsupported study task'):
            worker.call('start', timeout=120, task='Nope', split='test', episode=0, folder='/tmp/x', media_prefix='/m')
        assert worker.alive()
    finally:
        worker.stop()
    assert not worker.alive()


def test_guided_rounds_use_only_verified_episodes(tmp_path, monkeypatch):
    verified = tmp_path/'guided_episodes.json'
    verified.write_text(json.dumps({'episodes': {'BinFill': [0], 'RouteStick': []}}))
    monkeypatch.setattr(plan, 'GUIDED_FILE', verified)
    assert plan.guided_pool('BinFill', [0, 1, 2]) == [0]
    assert plan.guided_pool('RouteStick', [0, 1, 2]) == [0, 1, 2]  # nothing verified: keep every episode
    assert plan.guided_pool('StopCube', [0, 1, 2]) == [0, 1, 2]    # not checked yet
    blocks = [dict(task='BinFill', practice=[0, 1, 2], episodes=[5])]
    history = [attempt('guided', 0, 0, 'fail')]
    assert plan.next_step(blocks, history)['episode'] == 0           # retries stay on the verified scene
    history.append(attempt('guided', 0, 0, 'success'))
    assert plan.next_step(blocks, history)['episode'] == 1           # practice still uses every episode
    stored = plan.build_blocks(['p1'], ['BinFill'], {'BinFill': 1}, {'BinFill': 3}, all_tasks=True)['p1'][0]
    assert stored['guided'] == [0] and stored['practice'] == [0, 1, 2]
