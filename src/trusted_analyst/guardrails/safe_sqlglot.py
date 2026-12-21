"""Run sqlglot on untrusted SQL without risking a native stack overflow or a starved pool.

sqlglot's parser and generator are compiled with mypyc here, so deep syntax trees recurse on the
C stack: a few hundred chained casts or JSON operators overflow the default thread stack (1 MB on
Windows) and kill the process with 0xC00000FD. No `except` can catch that, and enumerating the
dangerous constructs does not scale. Instead, ALL sqlglot work on untrusted SQL (parse, walk,
transform, render) runs on dedicated worker threads created with a large stack:

* `SQLGLOT_STACK_BYTES` = 128 MB per worker (Windows refuses 256 MB: its limit is exclusive).
  Reserved address space, committed only as used. `threading.stack_size` is process-global, so
  it is swapped only while our threads are created, under a lock, and restored right after.
  Caveat: a thread that other code starts during that short window also gets a 128 MB stack
  (harmless: reserved, not committed). A thread that other code starts with its own stack size
  set is unaffected.
* the interpreter recursion limit is raised to `SQLGLOT_RECURSION_LIMIT` so interpreted
  recursion inside sqlglot ends in a catchable `RecursionError` long before the C stack runs out.
  (The limit is process-wide in CPython; on 3.12 pure-Python frames do not use the C stack, so a
  higher limit does not make other threads' C stacks overflow.)
* inputs stay bounded by `sql_guard.precheck_sql` (20,000 characters / 5,000 tokens) and, before
  any superlinear step, by `sql_guard.STRUCTURE_CAPS`.

Measured headroom (tests/unit/guardrails/test_round2_regressions.py pushes 25 shapes to the caps):
every shape returns a result or a clean `ParseError` / `RecursionError` with a 32 MB stack at the
20,000-frame limit, so 128 MB leaves at least 4x headroom.

Liveness: a caller waits at most `timeout`. Then its job is cancelled: if still queued it is
skipped at dequeue, and if already running, its worker is retired (it exits once the job
returns; Python threads cannot be killed) and replaced by a fresh one. At most
`SQLGLOT_MAX_THREADS` threads, retired ones included, exist at once; past that, nothing is
replaced and a warning is logged. A timeout raises `SqlglotTimeoutError`, which callers treat as
"unavailable, try again", never as a verdict on the SQL.

`run_sqlglot_safely(fn, *args)` runs `fn` on a worker and returns its result. `fn` must return
plain data (decisions, strings, numbers), never sqlglot nodes: processing a deep tree on the
caller's small stack would reintroduce the crash, so returning an `Expression` is refused.
Exceptions come back as `SqlglotWorkerError` with only the original type name and message (no
traceback holding the tree).
"""

from __future__ import annotations

import itertools
import logging
import queue
import sys
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from sqlglot import exp

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

SQLGLOT_STACK_BYTES: Final = 128 << 20
SQLGLOT_RECURSION_LIMIT: Final = 20_000
SQLGLOT_WORKERS: Final = 4
SQLGLOT_MAX_THREADS: Final = 12
DEFAULT_TIMEOUT_S: Final = 10.0


class SqlglotWorkerError(Exception):
    """`fn` raised on the worker (or timed out). `kind` is the original exception type name."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        self.message = message
        super().__init__(f"{kind}: {message}")


class SqlglotTimeoutError(SqlglotWorkerError):
    """No result within the timeout (busy pool or slow work): an availability problem."""

    def __init__(self, timeout: float) -> None:
        super().__init__("TimeoutError", f"sqlglot work took longer than {timeout}s")


_QUEUED, _RUNNING, _FINISHED, _CANCELLED = range(4)


@dataclass
class _Job:
    fn: Callable[..., Any] | None
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    done: threading.Event = field(default_factory=threading.Event)
    lock: threading.Lock = field(default_factory=threading.Lock)
    state: int = _QUEUED
    worker: _Worker | None = None
    value: Any = None
    error: SqlglotWorkerError | None = None


@dataclass
class _Worker:
    name: str
    retired: bool = False


class _Workers:
    def __init__(self, count: int, stack_bytes: int, max_threads: int) -> None:
        self._jobs: queue.SimpleQueue[_Job] = queue.SimpleQueue()
        self._stack_bytes = stack_bytes
        self._max_threads = max_threads
        self._alive = 0  # threads that exist, retired ones included
        self._lock = threading.Lock()
        self._ids = itertools.count()
        if sys.getrecursionlimit() < SQLGLOT_RECURSION_LIMIT:
            sys.setrecursionlimit(SQLGLOT_RECURSION_LIMIT)
        for _ in range(count):
            self._spawn()

    @property
    def alive(self) -> int:
        with self._lock:
            return self._alive

    def _spawn(self) -> bool:
        with self._lock:
            if self._alive >= self._max_threads:
                return False
            self._alive += 1
            worker = _Worker(f"sqlglot-{next(self._ids)}")
        # threading.stack_size is process-global: set it only while creating our thread.
        with _STACK_SIZE_LOCK:
            previous = threading.stack_size(self._stack_bytes)
            try:
                threading.Thread(
                    target=self._loop, args=(worker,), name=worker.name, daemon=True
                ).start()
            finally:
                threading.stack_size(previous)
        return True

    def _loop(self, worker: _Worker) -> None:
        _local.is_worker = True
        try:
            while not worker.retired:
                job = self._jobs.get()
                with job.lock:
                    if job.state == _CANCELLED:
                        job.fn, job.args, job.kwargs = None, (), {}
                        continue  # the caller gave up while it was queued
                    job.state = _RUNNING
                    job.worker = worker
                self._run(job)
        finally:
            with self._lock:
                self._alive -= 1

    @staticmethod
    def _run(job: _Job) -> None:
        try:
            assert job.fn is not None  # noqa: S101 - internal invariant
            value = job.fn(*job.args, **job.kwargs)
            if isinstance(value, exp.Expression | list | tuple) and _holds_nodes(value):
                raise TypeError("run_sqlglot_safely: fn must not return sqlglot nodes")
            job.value = value
        except BaseException as exc:  # everything goes back as plain data
            job.error = SqlglotWorkerError(type(exc).__name__, str(exc)[:2000])
        finally:
            job.fn, job.args, job.kwargs = None, (), {}
            with job.lock:
                if job.state == _RUNNING:
                    job.state = _FINISHED
            job.done.set()

    def submit(self, job: _Job) -> None:
        self._jobs.put(job)

    def cancel(self, job: _Job) -> None:
        """The caller timed out: skip the job if queued, replace its worker if running."""
        with job.lock:
            state = job.state
            if state in (_QUEUED, _RUNNING):
                job.state = _CANCELLED
            worker = job.worker
        if state == _RUNNING and worker is not None:
            worker.retired = True  # exits after this job; its result is discarded
            if self._spawn():
                logger.warning("sqlglot worker %s stuck past the timeout: replaced", worker.name)
            else:
                logger.warning(
                    "sqlglot worker %s stuck past the timeout; %d threads alive (max %d): "
                    "not replaced",
                    worker.name,
                    self.alive,
                    self._max_threads,
                )


def _holds_nodes(value: Any) -> bool:
    if isinstance(value, exp.Expression):
        return True
    return isinstance(value, list | tuple) and any(isinstance(v, exp.Expression) for v in value)


_local = threading.local()
_STACK_SIZE_LOCK: Final = threading.Lock()
_POOL_LOCK: Final = threading.Lock()
_pool: _Workers | None = None


def _workers() -> _Workers:
    global _pool  # lazily created process-wide pool
    with _POOL_LOCK:
        if _pool is None:
            _pool = _Workers(SQLGLOT_WORKERS, SQLGLOT_STACK_BYTES, SQLGLOT_MAX_THREADS)
        return _pool


def run_sqlglot_safely[T](
    fn: Callable[..., T], *args: Any, timeout: float = DEFAULT_TIMEOUT_S, **kwargs: Any
) -> T:
    """Run `fn(*args, **kwargs)` on a large-stack sqlglot worker and return its plain result.

    Raises `SqlglotTimeoutError` after `timeout` seconds (the job is cancelled) and
    `SqlglotWorkerError` when `fn` raised. Called from a worker (nested use), `fn` runs inline:
    submitting would deadlock a busy pool.
    """
    if getattr(_local, "is_worker", False):
        return fn(*args, **kwargs)
    return _run_on(_workers(), fn, args, kwargs, timeout)


def _run_on[T](
    pool: _Workers,
    fn: Callable[..., T],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    timeout: float,
) -> T:
    job = _Job(fn, args, kwargs)
    pool.submit(job)
    if not job.done.wait(timeout):
        pool.cancel(job)
        raise SqlglotTimeoutError(timeout)
    if job.error is not None:
        raise job.error
    return job.value  # type: ignore[no-any-return]


def safe_parse_ok(sql: str, *, dialect: str = "postgres") -> tuple[int, str | None]:
    """Parse on a worker; return (number of statements, error or None). Never returns nodes."""
    import sqlglot

    def parse() -> tuple[int, str | None]:
        try:
            return len([s for s in sqlglot.parse(sql, read=dialect) if s is not None]), None
        except Exception as exc:
            return 0, f"{type(exc).__name__}: {str(exc)[:300]}"

    return run_sqlglot_safely(parse)


__all__ = [
    "SQLGLOT_RECURSION_LIMIT",
    "SQLGLOT_STACK_BYTES",
    "SqlglotTimeoutError",
    "SqlglotWorkerError",
    "run_sqlglot_safely",
    "safe_parse_ok",
]
