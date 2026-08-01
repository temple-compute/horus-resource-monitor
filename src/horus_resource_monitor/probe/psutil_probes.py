# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Probes that measure with :mod:`psutil`, from the orchestrator process.

Only usable when the work runs on the orchestrator's own machine — which the
target says, not the executor. Everything else falls back to the on-host shell
sampler.
"""

import os
import time
from typing import TYPE_CHECKING, Any, ClassVar

import psutil
from horus_runtime.core.resources import (
    InProcessScope,
    ProcessTreeScope,
    ResourceScope,
)
from horus_runtime.core.target.base import BaseTarget
from pydantic import PrivateAttr

from horus_resource_monitor.probe.base import PollingProbe
from horus_resource_monitor.wrapper import ATTR_ESTIMATED

if TYPE_CHECKING:
    from horus_runtime.core.task.base import BaseTask

_KB = 1024

# psutil raises these while walking a tree that is dying under us, which is
# the normal case rather than an error: a task's helper processes come and go
# between the moment we list them and the moment we read them.
_GONE = (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess)


def _snapshot(pid: int) -> dict[str, Any] | None:
    """
    Totals for the process tree rooted at *pid*, or ``None`` if it is gone.

    Descendants are included because a task's work is rarely the process we
    spawned: that one is usually a shell that forks the real thing.
    """
    try:
        root = psutil.Process(pid)
        procs = [root, *root.children(recursive=True)]
    except _GONE:
        return None

    row: dict[str, Any] = {"t": time.time(), "rss_kb": 0.0, "cpu_s": 0.0}
    reads = writes = 0.0
    io_seen = False
    for proc in procs:
        try:
            # One syscall batch per process instead of one per metric; a wide
            # tree sampled ten times a second makes that difference visible.
            with proc.oneshot():
                row["rss_kb"] += proc.memory_info().rss / _KB
                times = proc.cpu_times()
                row["cpu_s"] += times.user + times.system
                # Per-process I/O counters do not exist on every platform
                # (macOS has none), and are restricted on some others.
                read_io = getattr(proc, "io_counters", None)
                counters = read_io() if read_io is not None else None
        except _GONE:
            continue
        except (NotImplementedError, OSError):
            continue
        if counters is None:
            continue
        io_seen = True
        reads += counters.read_bytes
        writes += counters.write_bytes

    if io_seen:
        row["io_read_b"] = reads
        row["io_write_b"] = writes
    return row


class ProcessTreeProbe(PollingProbe):
    """
    Walks the task's process tree with :mod:`psutil`.

    The precise answer when the work is a local process tree: real sub-second
    resolution and per-process I/O counters, neither of which the portable
    shell sampler can reach.
    """

    kind: str = "process_tree"
    priority: ClassVar[int] = 100

    _pid: int | None = PrivateAttr(default=None)

    @classmethod
    def supports(cls, scope: ResourceScope, target: BaseTarget) -> bool:
        """
        Process trees, but only ones this machine can actually see.
        """
        return (
            isinstance(scope, ProcessTreeScope)
            and target.is_orchestrator_local
        )

    async def start(self, task: "BaseTask", scope: ResourceScope) -> None:
        """
        Take the pid from the scope when it already has one.

        It usually does not: the scope is asked for before the executor spawns
        anything, so the pid arrives later through :meth:`attach_pid`.
        """
        await super().start(task, scope)
        if isinstance(scope, ProcessTreeScope) and scope.pid is not None:
            self.attach_pid(scope.pid)

    def attach_pid(self, pid: int) -> None:
        """
        Adopt the task's pid and sample it immediately.

        Immediately, rather than on the next tick, because a short task can be
        over before the loop next wakes: this is the sample that keeps a
        sub-second task from reporting an empty series. Later pids are ignored
        — a task's own command is the first thing it runs, anything after is
        the plugin's own bookkeeping.
        """
        if self._pid is not None:
            return
        self._pid = pid
        self.record(_snapshot(pid))

    async def _sample(self) -> dict[str, Any] | None:
        """Totals over the tree, or nothing while there is no pid yet."""
        if self._pid is None:
            return None
        return _snapshot(self._pid)


class InProcessProbe(PollingProbe):
    """
    Measures the orchestrator process itself, as a delta over a baseline.

    The task runs *inside* this process, so its usage cannot be separated from
    everything else in flight. Reporting the raw numbers would attribute the
    orchestrator's whole resting footprint to the task, so what is reported is
    the growth since the task started — and every sample is flagged an
    estimate, because concurrent tasks move the same numbers.
    """

    kind: str = "in_process"
    priority: ClassVar[int] = 100
    attribution: ClassVar[str] = ATTR_ESTIMATED

    _pid: int = PrivateAttr(default=0)
    _baseline: dict[str, Any] | None = PrivateAttr(default=None)

    @classmethod
    def supports(cls, scope: ResourceScope, target: BaseTarget) -> bool:
        """In-process work, wherever the target nominally points."""
        del target
        return isinstance(scope, InProcessScope)

    async def start(self, task: "BaseTask", scope: ResourceScope) -> None:
        """Record the baseline, then sample at once: never an empty series."""
        pid = scope.pid if isinstance(scope, InProcessScope) else None
        self._pid = pid if pid is not None else os.getpid()
        self._baseline = _snapshot(self._pid)
        await super().start(task, scope)
        await self.sample_once()

    async def _sample(self) -> dict[str, Any] | None:
        """Growth since the baseline, never negative."""
        row = _snapshot(self._pid)
        if row is None or self._baseline is None:
            return row
        for key, base in self._baseline.items():
            if key != "t" and key in row:
                row[key] = max(0.0, row[key] - base)
        return row
