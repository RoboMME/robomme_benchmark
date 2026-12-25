"""HTTP server: personal links, the per-task tutorial then test flow, and simulator proxying.

There is no participant sign-in. Each person opens their own link, ``/<name>``, and every request
names them (``/api/u/<name>/...``), so any number of people can play at the same time, on separate
computers or in tabs of one browser. Progress is saved per name; opening the link again resumes it.
Only the statistics page (``/admin``) needs a password.

The server walks each person through their own plan in ``study.json``: for every task a guided and a
practice round on training episodes, then that task's assigned held-out test rounds.
"""

import json
import re
import secrets
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from robomme_plus.control.choices import MENUS, NO_POINT

from .plan import utc_now
from .stats import episode_levels, summarize
from .tasks import task_card
from .workers import StudyBusy, WorkerError

WEB = Path(__file__).resolve().parents[1]/'web'/'study'
PAGE = ('index.html', 'text/html; charset=utf-8')
STATIC = {'/': PAGE, '/admin': PAGE,
          '/app.js': ('app.js', 'text/javascript; charset=utf-8'),
          '/style.css': ('style.css', 'text/css; charset=utf-8')}
MEDIA = re.compile(r'/media/([0-9a-f]{32})/((?:timeline|turn)-(0|[1-9]\d{0,4})(\.mp4|-(?:front|wrist)\.jpg))')
LINK = re.compile(r'/([A-Za-z0-9_-]+)/?')
USER_API = re.compile(r'/api/u/([A-Za-z0-9_-]+)/([a-z]+)')
COOKIE = 'robomme_study_admin'  # the statistics page only
SESSION_SECONDS = 12*3600
WAIT_SECONDS = 20
UNKNOWN_LINK = 'This link does not belong to anyone in the study. Please check it for typos.'
LOGIN_LIMIT, LOGIN_WINDOW = 8, 600
TERMINAL = ('success', 'fail', 'timeout')
SETUP_MESSAGE = 'The robot could not be set up for this round. Please try again in a moment.'
CRASH_MESSAGE = ('Something went wrong in the simulator, so this round stopped. It has been saved, '
                 'and the round will start again from the beginning.')


class Unauthorized(Exception):
    pass


class Conflict(Exception):
    pass


class TooManyAttempts(Exception):
    pass


class Active:
    def __init__(self, attempt, folder, token, step):
        self.attempt, self.folder, self.token, self.step = attempt, folder, token, step
        self.state = None
        self.result = None  # recorded outcome once the round is over

    @property
    def done(self):
        return self.result is not None


class StudyApp:
    def __init__(self, study, pool, secure_cookies=False):
        self.study, self.pool, self.secure_cookies = study, pool, secure_cookies
        self.sessions, self.active, self.jobs, self.failures = {}, {}, {}, {}
        self.lock = threading.Lock()
        self.executor = ThreadPoolExecutor(max_workers=64, thread_name_prefix='study-job')
        self.demo_replay = bool(study.config.get('demo_replay', True))
        from robomme_plus import BenchmarkEnvBuilder
        self.titles = {task: task for task in BenchmarkEnvBuilder.get_task_list()}  # shown as task names
        try:
            self.levels = episode_levels(study.config['test_split'], list(self.titles))
        except Exception as error:  # the dashboard then omits the per-level breakdown
            print(f'{utc_now()} episode levels unavailable: {error}', flush=True)
            self.levels = {}
        study.mark_interrupted()

    # ----- admin sign-in -----
    def login(self, password, address):
        keys = [('admin', ''), ('ip', address)]
        now = time.time()
        with self.lock:
            for key in keys:
                count, since = self.failures.get(key, (0, now))
                if now - since > LOGIN_WINDOW:
                    self.failures.pop(key, None)
                elif count >= LOGIN_LIMIT:
                    raise TooManyAttempts('Too many tries. Please wait ten minutes.')
        name = self.study.authenticate_admin(password)
        with self.lock:
            if name is None:
                for key in keys:
                    count, since = self.failures.get(key, (0, now))
                    self.failures[key] = (count + 1, since)
                raise Unauthorized('That password is not correct.')
            for key in keys:
                self.failures.pop(key, None)
            token = secrets.token_urlsafe(32)
            self.sessions[token] = [name, now + SESSION_SECONDS]
        return token, name

    def logout(self, token):
        with self.lock:
            self.sessions.pop(token, None)

    def session(self, token):
        """The admin's name for a live session, else None."""
        with self.lock:
            entry = self.sessions.get(token)
            if entry is None or entry[1] < time.time():
                self.sessions.pop(token, None)
                return None
            entry[1] = time.time() + SESSION_SECONDS
            return entry[0]

    def admin_me(self, name):
        return dict(admin=True, user=name)

    def statistics(self):
        live = {}
        with self.lock:
            for user, item in self.active.items():
                if not item.done:
                    live[user] = 'in a round'
            simulators = len(self.pool.workers)
        return summarize(self.study, self.titles, self.levels, live, simulators)

    # ----- state -----
    def busy_users(self):
        with self.lock:
            return {user for user, item in self.active.items() if not item.done} | {
                user for user, job in self.jobs.items() if not job.done()}

    def describe(self, user, step):
        return None if step is None else dict(step, card=task_card(step['task'], MENUS, NO_POINT))

    def open(self, user):
        """A participant opened (or reloaded) their link: their saved state, with a simulator warming up."""
        if self.pool.existing(user) is None and not self.study.finished(user):
            self.pool.warm(user, self.busy_users())
        return self.me(user)

    def me(self, user):
        progress = self.study.progress(user)
        active = self.active.get(user)
        state = None if active is None else active.state
        overview = self.study.overview(user)
        for block in overview['blocks']:
            block['title'] = block['task']
        return dict(user=user, intro_done=progress['intro_done'], overview=overview,
                    next=self.describe(user, self.study.next_step(user)),
                    choices=[self.describe(user, step) for step in self.study.choices(user)],
                    finished=self.study.finished(user),
                    active=None if active is None else dict(id=active.token, step=self.describe(user, active.step),
                                                            state=state, result=active.result),
                    pending=self._pending(user) is not None, demo_replay=self.demo_replay)

    def _pending(self, user):
        with self.lock:
            job = self.jobs.get(user)
            if job is not None and job.done():
                del self.jobs[user]
                job = None
            return job

    def _job(self, user, work):
        with self.lock:
            job = self.jobs.get(user)
            if job is not None and not job.done():
                raise Conflict('The robot is still busy with your last request.')
            job = self.jobs[user] = self.executor.submit(work)
        return self.wait(user, job)

    def wait(self, user, job=None):
        job = job or self._pending(user)
        if job is None:
            return self.me(user)
        try:
            return job.result(WAIT_SECONDS)
        except FutureTimeout:
            return dict(pending=True)
        finally:
            if job.done():
                with self.lock:
                    if self.jobs.get(user) is job:
                        del self.jobs[user]

    def _crash(self, user, active, error):
        self.study.finish(user, active.attempt['id'], 'interrupted', error=str(error))
        with self.lock:
            if self.active.get(user) is active:
                del self.active[user]
        self.pool.drop(user)

    def _live(self, user):
        if self._pending(user) is not None:
            raise Conflict('The robot is still busy with your last request.')
        active = self.active.get(user)
        if active is None or active.state is None:
            raise ValueError('There is no round in progress. Reload the page to continue.')
        if active.done:
            raise ValueError('This round has already ended.')
        return active

    # ----- actions -----
    def set_intro_done(self, user):
        self.study.set_intro_done(user)
        return self.me(user)

    def start(self, user, block=None):
        with self.study.lock(user):
            active = self.active.get(user)
            if active is not None and not active.done:
                return self.me(user)  # resume
            if self.study.finished(user):
                raise ValueError('You have finished every task. Thank you!')
            step = self.study.next_step(user, block=block)
            if step is None:
                raise ValueError('Choose a task first.')
            if step['kind'] == 'test' and not self.study.progress(user)['intro_done']:
                raise ValueError('Please finish the introduction first.')
            busy = self.busy_users()
            attempt, folder = self.study.begin(user, step)
            active = Active(attempt, folder, secrets.token_hex(16), step)
            with self.lock:
                self.active[user] = active

        def work():
            try:
                worker = self.pool.get(user, busy)
                state = worker.call('start', task=step['task'], split=step['split'], episode=step['episode'],
                                    folder=str(folder), media_prefix=f'/media/{active.token}',
                                    hints=step['kind'] == 'guided' and step['split'] == 'train',
                                    demo_replay=self.demo_replay)
            except Exception as error:
                # The participant has seen nothing of this episode, so this is not an attempt.
                self.study.discard(user, attempt['id'])
                with self.lock:
                    if self.active.get(user) is active:
                        del self.active[user]
                if isinstance(error, StudyBusy):
                    raise
                print(f'{utc_now()} {user}: could not start {attempt["id"]}: {error}', flush=True)
                self.pool.drop(user)
                raise WorkerError(SETUP_MESSAGE) from error
            active.state = state
            return self.me(user)

        return self._job(user, work)

    def preview(self, user, turn, action):
        active = self._live(user)
        worker = self.pool.existing(user)
        if worker is None:
            self._crash(user, active, 'simulator process missing')
            raise WorkerError(CRASH_MESSAGE)
        try:
            return worker.call('preview', timeout=60, turn=turn, action=action)
        except WorkerError as error:
            self._crash(user, active, error)
            raise WorkerError(CRASH_MESSAGE) from error

    def step(self, user, turn, action):
        active = self._live(user)

        def work():
            worker = self.pool.existing(user)
            try:
                if worker is None:
                    raise WorkerError('simulator process missing')
                state = worker.call('step', turn=turn, action=action)
            except WorkerError as error:
                self._crash(user, active, error)
                raise WorkerError(CRASH_MESSAGE) from error
            active.state = state
            if state['done']:
                self._record(user, active, state['status'] if state['status'] in TERMINAL else 'interrupted', worker)
            return self.me(user)

        return self._job(user, work)

    def _record(self, user, active, outcome, worker):
        summary = {}
        try:
            summary = worker.call('close', timeout=120) or {}
        except Exception as error:
            summary = dict(close_error=str(error))
        state = active.state or {}
        summary.update(commands=state.get('turn', summary.get('commands', 0)),
                       control_step=state.get('control_step', summary.get('control_step', 0)))
        summary.pop('status', None)
        self.study.finish(user, active.attempt['id'], outcome, **summary)
        active.result = outcome
        if outcome == 'interrupted':
            with self.lock:
                if self.active.get(user) is active:
                    del self.active[user]

    def leave(self, user, turn):
        active = self._live(user)
        if turn != active.state['turn']:
            raise ValueError('This page is out of date. Reload to continue.')
        if active.step['kind'] != 'test':
            raise ValueError('Guided and practice rounds cannot be ended early.')
        worker = self.pool.existing(user)
        outcome = 'gave_up'
        if worker is None:
            self.study.finish(user, active.attempt['id'], outcome, commands=active.state['turn'],
                              control_step=active.state['control_step'])
            active.result = outcome
        else:
            self._record(user, active, outcome, worker)
        return self.me(user)

    def acknowledge(self, user):
        with self.lock:
            active = self.active.get(user)
            if active is not None and active.done:
                del self.active[user]
        return self.me(user)

    def media(self, token, name, turn):
        """A file of an open round. The 128-bit ``token`` is known only to that participant's page."""
        with self.lock:
            active = next((item for item in self.active.values() if item.token == token), None)
        if active is None or active.state is None or turn > active.state['turn']:
            return None
        if name in ('turn-0.mp4', 'timeline-0.mp4') and active.state['turn'] > 0 and not self.demo_replay:
            return None
        path = active.folder/name
        return path if path.is_file() else None

    def reset_debug(self, user):
        """Admin action: archive a debug account's progress so it starts again from the welcome page."""
        from .plan import reset_progress
        if user not in self.study.config['participants']:
            raise ValueError(f'Unknown account {user!r}')
        if not self.study.is_debug(user):
            raise ValueError('Only debug accounts can be reset')
        with self.study.lock(user):
            if self._pending(user) is not None:
                raise Conflict('That account is waiting for the robot; try again in a moment.')
            with self.lock:
                self.active.pop(user, None)
            self.pool.drop(user)
            reset_progress(self.study.root, user)
        return self.statistics()

    # ----- housekeeping -----
    def housekeeping(self):
        now = time.time()
        with self.lock:
            for token in [token for token, entry in self.sessions.items() if entry[1] < now]:  # [admin, expires]
                del self.sessions[token]
        self.pool.reap(self.busy_users())

    def close(self):
        for user, active in list(self.active.items()):
            if not active.done:
                self.study.finish(user, active.attempt['id'], 'interrupted', error='server stopped')
        self.pool.close()
        self.executor.shutdown(wait=False, cancel_futures=True)


def turn_of(data):
    turn = data.get('turn')
    if type(turn) is not int:
        raise ValueError('This page is out of date. Reload to continue.')
    return turn


class Handler(BaseHTTPRequestHandler):
    server_version = 'RoboMMEStudy/1'
    protocol_version = 'HTTP/1.1'

    def headers_common(self, kind, size, private=True):
        self.send_header('Content-Type', kind)
        self.send_header('Content-Length', str(size))
        self.send_header('X-Content-Type-Options', 'nosniff')
        self.send_header('Referrer-Policy', 'no-referrer')
        self.send_header('X-Frame-Options', 'DENY')
        self.send_header('Content-Security-Policy', "default-src 'self'; img-src 'self' data:; media-src 'self'; "
                         "style-src 'self'; script-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        self.send_header('Cache-Control', 'private, no-store' if private else 'no-cache')

    def send_json(self, data, status=HTTPStatus.OK, cookie=None):
        body = json.dumps(data).encode()
        self.send_response(status)
        self.headers_common('application/json', len(body))
        if cookie is not None:
            self.send_header('Set-Cookie', cookie)
        self.end_headers()
        self.wfile.write(body)

    def cookie(self, value, max_age):
        secure = self.server.app.secure_cookies or self.headers.get('X-Forwarded-Proto') == 'https'
        return (f'{COOKIE}={value}; Path=/; HttpOnly; SameSite=Strict; Max-Age={max_age}' +
                ('; Secure' if secure else ''))

    def token(self):
        jar = SimpleCookie()
        try:
            jar.load(self.headers.get('Cookie', ''))
        except Exception:
            return None
        return jar[COOKIE].value if COOKIE in jar else None

    def admin(self):
        """The signed-in admin's name, or None."""
        token = self.token()
        return self.server.app.session(token) if token else None

    def send_file(self, path, kind, private=True, status=200):
        size = path.stat().st_size
        start, end = 0, size - 1
        request = self.headers.get('Range')
        if request:
            match = re.fullmatch(r'bytes=(\d+)-(\d*)', request.strip())
            if not match:
                return self.send_error(416)
            start = int(match[1])
            end = min(int(match[2]), end) if match[2] else end
            if not 0 <= start <= end:
                return self.send_error(416)
        self.send_response(206 if request else status)
        self.headers_common(kind, end - start + 1, private)
        self.send_header('Accept-Ranges', 'bytes')
        if request:
            self.send_header('Content-Range', f'bytes {start}-{end}/{size}')
        self.end_headers()
        with path.open('rb') as stream:
            stream.seek(start)
            remaining = end - start + 1
            while remaining:
                chunk = stream.read(min(remaining, 65536))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    return
                remaining -= len(chunk)

    def do_GET(self):
        path = urlsplit(self.path).path
        app = self.server.app
        if path in STATIC:
            name, kind = STATIC[path]
            return self.send_file(WEB/name, kind, private=False)
        if match := LINK.fullmatch(path):  # /<name>; the page itself explains a name that does not exist
            known = app.study.participant(match[1]) is not None
            return self.send_file(WEB/PAGE[0], PAGE[1], private=False, status=200 if known else 404)
        if path in ('/api/admin/me', '/api/admin/stats'):
            admin = self.admin()
            if admin is None:
                return self.send_json({'error': 'Please sign in.'}, HTTPStatus.UNAUTHORIZED)
            return self.send_json(app.admin_me(admin) if path.endswith('/me') else app.statistics())
        if (match := USER_API.fullmatch(path)) and match[2] == 'me':
            user = app.study.participant(match[1])
            if user is None:
                return self.send_json({'error': UNKNOWN_LINK}, HTTPStatus.NOT_FOUND)
            return self.send_json(app.open(user))
        if match := MEDIA.fullmatch(path):
            file = app.media(match[1], match[2], int(match[3]))
            if file is not None:
                return self.send_file(file, 'video/mp4' if match[4] == '.mp4' else 'image/jpeg')
        self.send_error(404)

    def do_POST(self):
        app = self.server.app
        path = urlsplit(self.path).path
        origin = self.headers.get('Origin')
        host = self.headers.get('X-Forwarded-Host') or self.headers.get('Host')
        if (origin and urlsplit(origin).netloc != host) or self.headers.get_content_type() != 'application/json':
            return self.send_error(403)
        try:
            size = int(self.headers.get('Content-Length', 0))
            if not 0 < size <= 8192:
                raise ValueError('Invalid request size')
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError('Expected a JSON object')
            if path == '/api/admin/login':
                address = (self.headers.get('X-Forwarded-For') or self.client_address[0]).split(',')[0].strip()
                token, admin = app.login(data.get('password', ''), address)
                return self.send_json(app.admin_me(admin), cookie=self.cookie(token, SESSION_SECONDS))
            if path == '/api/admin/logout':
                token = self.token()
                if token:
                    app.logout(token)
                return self.send_json({'ok': True}, cookie=self.cookie('', 0))
            if path == '/api/admin/reset':
                if self.admin() is None:
                    raise Unauthorized('Please sign in.')
                return self.send_json(app.reset_debug(str(data.get('user', ''))))
            match = USER_API.fullmatch(path)
            if match is None:
                return self.send_error(404)
            user = app.study.participant(match[1])
            if user is None:
                return self.send_json({'error': UNKNOWN_LINK}, HTTPStatus.NOT_FOUND)
            path = match[2]
            routes = {
                'intro': lambda: app.set_intro_done(user),
                'start': lambda: app.start(user, block=data.get('block')),
                'wait': lambda: app.wait(user),
                'preview': lambda: app.preview(user, turn_of(data), data.get('action')),
                'step': lambda: app.step(user, turn_of(data), data.get('action')),
                'leave': lambda: app.leave(user, turn_of(data)),
                'continue': lambda: app.acknowledge(user),
            }
            if path not in routes:
                return self.send_error(404)
            return self.send_json(routes[path]())
        except Unauthorized as error:
            return self.send_json({'error': str(error)}, HTTPStatus.UNAUTHORIZED)
        except TooManyAttempts as error:
            return self.send_json({'error': str(error)}, HTTPStatus.TOO_MANY_REQUESTS)
        except Conflict as error:
            return self.send_json({'error': str(error)}, HTTPStatus.CONFLICT)
        except StudyBusy as error:
            return self.send_json({'error': str(error)}, HTTPStatus.SERVICE_UNAVAILABLE)
        except WorkerError as error:
            return self.send_json({'error': str(error), 'crashed': True}, HTTPStatus.INTERNAL_SERVER_ERROR)
        except (ValueError, TypeError, KeyError, IndexError, json.JSONDecodeError) as error:
            return self.send_json({'error': str(error) or 'Invalid request'}, HTTPStatus.BAD_REQUEST)
        except Exception:
            import traceback
            traceback.print_exc()
            return self.send_json({'error': 'Unexpected server error; please tell the study organizer.'},
                                  HTTPStatus.INTERNAL_SERVER_ERROR)


class StudyServer(ThreadingHTTPServer):
    daemon_threads = True
    request_queue_size = 128  # many people opening their links at once


def make_server(app, host='127.0.0.1', port=8877):
    server = StudyServer((host, port), Handler)
    server.app = app
    return server


def serve(app, host, port):
    server = make_server(app, host, port)
    stop = threading.Event()

    def tick():
        while not stop.wait(60):
            try:
                app.housekeeping()
            except Exception:
                import traceback
                traceback.print_exc()

    def stop_on_sigterm(signum, frame):
        raise KeyboardInterrupt  # same clean shutdown as Ctrl-C: open rounds are saved as interrupted

    signal.signal(signal.SIGTERM, stop_on_sigterm)
    threading.Thread(target=tick, daemon=True).start()
    print(f'{utc_now()} Human study on http://{host}:{server.server_port}', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        app.close()
        server.server_close()
