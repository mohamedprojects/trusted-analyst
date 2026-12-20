"""Run sqlglot on untrusted SQL without risking a native stack overflow.

sqlglot's parser and generator are compiled with mypyc here, so deep syntax trees recurse on the
C stack: a few hundred chained casts or JSON operators overflow the default thread stack (1 MB on
Windows) and kill the process with 0xC00000FD. No `except` can catch that, and enumerating the
dangerous constructs does not scale. Instead, ALL sqlglot work on untrusted SQL (parse, walk,
transform, render) runs on dedicated worker threads created with a large stack:

* `SQLGLOT_STACK_BYTES` = 128 MB per worker (Windows refuses 256 MB: its limit is exclusive).
  Reserved address space, committed only as used.
* the interpreter recursion limit is raised to `SQLGLOT_RECURSION_LIMIT` so interpreted
  recursion inside sqlglot ends in a catchable `RecursionError` long before the C stack runs out.
  (The limit is process-wide in CPython; on 3.12 pure-Python frames do not use the C stack, so a
  higher limit does not make other threads' C stacks overflow.)
* inputs stay bounded by `sql_guard.precheck_sql` (20,000 characters / 5,000 tokens).

Measured headroom (tests/unit/guardrails/test_safe_sqlglot.py pushes 24+ shapes to the caps): every
shape returns a result or a clean `ParseError` / `RecursionError` with a 32 MB stack at the
20,000-frame limit, so 128 MB leaves at least 4x headroom.

`run_sqlglot_safely(fn, *args)` runs `fn` on a worker and returns its result. `fn` must return
plain data (decisions, strings, numbers), never sqlglot nodes: processing a deep tree on the
caller's small stack would reintroduce the crash, so returning an `Expression` is refused.
Exceptions come back as `SqlglotWorkerError` with only the original type name and message (no
traceback holding the tree).
"""

from __future__ import annotations

import queue
import sys
import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

from sqlglot import exp

if TYPE_CHECKING:
    from collections.abc import Callable

SQLGLOT_STACK_BYTES: Final = 128 << 20
SQLGLOT_RECURSION_LIMIT: Final = 20_000
SQLGLOT_WORKERS: Final = 4
DEFAULT_TIMEOUT_S: Final = 30.0


class SqlglotWorkerError(Exception):
    """`fn` raised on the worker (or timed out). `kind` is the original exception type name."""

    def __init__(self, kind: str, message: str) -> None:
        self.kind = kind
        self.message = message
        super().__init__(f"{kind}: {message}")


@dataclass
class _Job:
    fn: Callable[..., Any] | None
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    done: threading.Event = field(default_factory=threading.Event)
    value: Any = None
    error: SqlglotWorkerError | None = None


class _Workers:
    def __init__(self, count: int, stack_bytes: int) -> None:
        self._jobs: queue.SimpleQueue[_Job] = queue.SimpleQueue()
        if sys.getrecursionlimit() < SQLGLOT_RECURSION_LIMIT:
            sys.setrecursionlimit(SQLGLOT_RECURSION_LIMIT)
        # threading.stack_size is process-global: set it only while creating our threads.
        with _STACK_SIZE_LOCK:
            previous = threading.stack_size(stack_bytes)
            try:
                self._threads = [
                    threading.Thread(target=self._loop, name=f"sqlglot-{i}", daemon=True)
                    for i in range(count)
                ]
                for thread in self._threads:
                    thread.start()
            finally:
                threading.stack_size(previous)

    def _loop(self) -> None:
        _local.is_worker = True
        while True:
            job = self._jobs.get()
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
                job.done.set()

    def submit(self, job: _Job) -> None:
        self._jobs.put(job)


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
            _pool = _Workers(SQLGLOT_WORKERS, SQLGLOT_STACK_BYTES)
        return _pool


def run_sqlglot_safely[T](
    fn: Callable[..., T], *args: Any, timeout: float = DEFAULT_TIMEOUT_S, **kwargs: Any
) -> T:
    """Run `fn(*args, **kwargs)` on a large-stack sqlglot worker and return its plain result.

    Called from a worker (nested use), `fn` runs inline: submitting would deadlock a busy pool.
    """
    if getattr(_local, "is_worker", False):
        return fn(*args, **kwargs)
    job = _Job(fn, args, kwargs)
    _workers().submit(job)
    if not job.done.wait(timeout):
        raise SqlglotWorkerError("TimeoutError", f"sqlglot work took longer than {timeout}s")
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
    "SqlglotWorkerError",
    "run_sqlglot_safely",
    "safe_parse_ok",
]
