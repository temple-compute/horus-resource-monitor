# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Read-and-emit half of the resource monitor.

Runs as ``horus.middleware.task`` middleware. After a task finishes, its
instrumentation result files exist on the target host; this reads them back
over the target channel (so it works for local *and* remote SSH targets),
parses them, and emits a :class:`TaskResourceEvent`.

The time *series* is not read here: a probe produces it live (see
:mod:`.executor_probe`), which is the only way to get one out of an executor
that never writes a file.
"""

import time

from horus_runtime.context import HorusContext
from horus_runtime.middleware.task import TaskMiddleware, TaskMiddlewareContext

from horus_resource_monitor.event.resource_event import TaskResourceEvent
from horus_resource_monitor.i18n import tr as _
from horus_resource_monitor.wrapper import (
    GPU_FILE,
    RUSAGE_FILE,
    parse_gpu,
    parse_rusage,
)


class TaskResourceMiddleware(TaskMiddleware):
    """
    Emit a task's aggregate resource metrics when it ends.

    A fresh instance is created per task (``AutoMiddleware
    .call_with_middleware`` instantiates the registry per context), so the
    timer state below is per-task and needs no keying.
    """

    _start: float = 0.0

    async def before(self, context: TaskMiddlewareContext) -> None:
        """
        Start the fallback wall-clock timer.
        """
        del context
        self._start = time.perf_counter()

    async def after(self, context: TaskMiddlewareContext) -> None:
        """
        Read and emit the task's resource metrics.

        The base ``wrap`` calls ``after`` from a ``finally`` block, so metrics
        are emitted even when the task fails.
        """
        elapsed = time.perf_counter() - self._start
        metrics = await self._collect(context, elapsed)
        self._emit(context, metrics)

    async def _collect(
        self, context: TaskMiddlewareContext, elapsed: float
    ) -> dict[str, float]:
        """
        Read the instrumentation files from the target and parse them.

        Falls back to the wall time measured here when the on-host rusage file
        is unavailable (e.g. no ``/usr/bin/time`` on the host).
        """
        task = context.task
        work = task.working_dir
        metrics: dict[str, float] = {}

        try:
            raw = await task.target.get_file(f"{work}/{RUSAGE_FILE}")
            metrics.update(parse_rusage(raw.decode("utf-8", "replace")))
        except Exception:
            pass

        try:
            raw = await task.target.get_file(f"{work}/{GPU_FILE}")
            gpu = parse_gpu(raw.decode("utf-8", "replace"))
            if gpu is not None:
                metrics.update(gpu)
        except Exception:
            pass

        metrics.setdefault("wall_s", elapsed)
        return metrics

    def _emit(
        self, context: TaskMiddlewareContext, metrics: dict[str, float]
    ) -> None:
        """
        Emit a :class:`TaskResourceEvent` for the task.
        """
        task = context.task
        rss_mb = metrics.get("peak_rss_kb", 0.0) / 1024
        HorusContext.get_context().bus.emit(
            TaskResourceEvent(
                task_id=task.id,
                task_name=task.name,
                data=metrics,
                message=_(
                    "Task %(task_name)s used %(rss).1f MB peak RAM, "
                    "%(cpu).0f%% CPU over %(wall).2fs."
                )
                % {
                    "task_name": task.name,
                    "rss": rss_mb,
                    "cpu": metrics.get("cpu_pct", 0.0),
                    "wall": metrics.get("wall_s", 0.0),
                },
            )
        )
