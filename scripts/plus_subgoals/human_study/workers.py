"""One simulator process per active participant, so 16 people never wait on each other."""

import multiprocessing
import threading
import time
import traceback


class WorkerError(RuntimeError):
    """The simulator process failed; the current round cannot continue."""


class StudyBusy(RuntimeError):
    """Every simulator slot is in use."""


def _serve(connection, environment):
    import os
    os.environ.update(environment)
    from .episode import EpisodeRunner
    runner = None
    while True:
        try:
            method, arguments = connection.recv()
        except (EOFError, OSError):
            break
        try:
            if method == 'warm':
                from robomme_plus.evaluation.runtime import make_episode  # noqa: F401
                import mani_skill.envs  # noqa: F401  (the slow import, done before the first round)
                result = True
            elif method == 'start':
                if runner is not None:
                    runner.close()
                runner = EpisodeRunner(**arguments)
                result = runner.start()
            elif method == 'close':
                result = runner.close() if runner is not None else None
                runner = None
            elif runner is None:
                raise ValueError('No active round')
            else:
                result = getattr(runner, method)(**arguments)
            connection.send(('ok', result))
        except (ValueError, TypeError, KeyError, IndexError) as error:
            connection.send(('invalid', str(error)))
        except Exception as error:
            traceback.print_exc()
            connection.send(('error', f'{type(error).__name__}: {error}'))
    if runner is not None:
        runner.close()


class ProcessWorker:
    def __init__(self, context, environment=None):
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, dict(environment or {})), daemon=True)
        self.process.start()
        child.close()
        self.lock = threading.Lock()
        self.used = time.monotonic()

    def alive(self):
        return self.process.is_alive()

    def call(self, method, timeout=900, **arguments):
        with self.lock:
            self.used = time.monotonic()
            try:
                self.connection.send((method, arguments))
                if not self.connection.poll(timeout):
                    self.stop()
                    raise WorkerError('The simulator did not respond in time')
                kind, value = self.connection.recv()
            except (EOFError, OSError) as error:
                self.stop()
                raise WorkerError('The simulator stopped unexpectedly') from error
            finally:
                self.used = time.monotonic()
        if kind == 'invalid':
            raise ValueError(value)
        if kind == 'error':
            raise WorkerError(value)
        return value

    def stop(self):
        try:
            self.connection.close()
        except OSError:
            pass
        self.process.join(5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(5)


class WorkerPool:
    """Maps participants to simulator processes, with a cap and an idle reaper."""

    def __init__(self, factory=None, limit=20, idle_seconds=1800):
        if factory is None:
            context = multiprocessing.get_context('spawn')
            factory = lambda: ProcessWorker(context)  # noqa: E731
        self.factory, self.limit, self.idle_seconds = factory, limit, idle_seconds
        self.workers = {}
        self.lock = threading.Lock()

    def get(self, user, busy_users=()):
        """Return the participant's worker, starting one if needed."""
        with self.lock:
            worker = self.workers.get(user)
            if worker is not None and not worker.alive():
                del self.workers[user]
                worker = None
            if worker is None:
                if len(self.workers) >= self.limit:
                    idle = [name for name, item in self.workers.items()
                            if name not in busy_users and not item.lock.locked()]
                    if not idle:
                        raise StudyBusy('All simulators are in use. Please try again in a minute.')
                    oldest = min(idle, key=lambda name: self.workers[name].used)
                    self.workers.pop(oldest).stop()
                worker = self.workers[user] = self.factory()
            return worker

    def existing(self, user):
        with self.lock:
            worker = self.workers.get(user)
            return worker if worker is not None and worker.alive() else None

    def warm(self, user, busy_users=()):
        """Start the participant's simulator and preload heavy imports in the background."""
        try:
            worker = self.get(user, busy_users)
        except StudyBusy:
            return
        threading.Thread(target=self._quiet_call, args=(worker, 'warm'), daemon=True).start()

    @staticmethod
    def _quiet_call(worker, method):
        try:
            worker.call(method)
        except Exception:
            pass

    def drop(self, user):
        with self.lock:
            worker = self.workers.pop(user, None)
        if worker is not None:
            worker.stop()

    def reap(self, busy_users=()):
        now = time.monotonic()
        with self.lock:
            stale = [name for name, item in self.workers.items() if name not in busy_users
                     and not item.lock.locked() and now - item.used > self.idle_seconds]
            workers = [self.workers.pop(name) for name in stale]
        for worker in workers:
            worker.stop()
        return stale

    def close(self):
        with self.lock:
            workers, self.workers = list(self.workers.values()), {}
        for worker in workers:
            worker.stop()
