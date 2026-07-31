# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Read-and-emit half of the resource monitor.

Runs as ``horus.middleware.task`` middleware. After a task finishes, its
instrumentation result files exist on the target host; this reads them back
over the target channel (so it works for local *and* remote SSH targets),
parses them, and emits a :class:`TaskResourceEvent`.
"""

import asyncio
import contextlib
import os
import time

from horus_runtime.context import HorusContext
from horus_runtime.logging import horus_logger
from horus_runtime.middleware.task import TaskMiddleware, TaskMiddlewareContext

from horus_resource_monitor.event.resource_event import (
    TaskResourceEvent,
    TaskResourceSampleEvent,
)
from horus_resource_monitor.i18n import tr as _
from horus_resource_monitor.wrapper import (
    GPU_FILE,
    RUSAGE_FILE,
    SAMPLES_FILE,
    parse_gpu,
    parse_rusage,
    parse_samples,
)

#: Seconds between reads of the running task's sample log.
STREAM_INTERVAL_ENV = "HORUS_RESOURCE_STREAM_INTERVAL"
DEFAULT_STREAM_INTERVAL = 5.0


def stream_interval() -> float:
    """
    Polling period in seconds, from :data:`STREAM_INTERVAL_ENV`.

    Falls back to the default on anything unparseable or non-positive.
    """
    try:
        value = float(os.environ.get(STREAM_INTERVAL_ENV, ""))
    except ValueError:
        return DEFAULT_STREAM_INTERVAL
    return value if value > 0 else DEFAULT_STREAM_INTERVAL


class TaskResourceMiddleware(TaskMiddleware):
    """
    Stream a task's resource samples while it runs, and emit its aggregate
    metrics when it ends.

    A fresh instance is created per task (``AutoMiddleware
    .call_with_middleware`` instantiates the registry per context), so the
    poller state below is per-task and needs no keying.
    """

    _start: float = 0.0
    _poller: asyncio.Task[None] | None = None
    _emitted: int = 0

    async def before(self, context: TaskMiddlewareContext) -> None:
        """
        Start the fallback wall-clock timer and the live sample poller.
        """
        self._start = time.perf_counter()
        self._emitted = 0
        self._poller = asyncio.create_task(self._stream(context))

    async def after(self, context: TaskMiddlewareContext) -> None:
        """
        Stop streaming, then read and emit the task's resource metrics.

        The base ``wrap`` calls ``after`` from a ``finally`` block, so metrics
        are emitted even when the task fails.
        """
        elapsed = time.perf_counter() - self._start
        try:
            await self._stop_poller()
            # The task has finished writing by now, so this last read is the
            # one that catches the tail of the series.
            await self._drain(context)
        finally:
            metrics = await self._collect(context, elapsed)
            self._emit(context, metrics)

    async def _stop_poller(self) -> None:
        """Cancel the background poller and wait for it to unwind."""
        if self._poller is None:
            return
        self._poller.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._poller
        self._poller = None

    async def _stream(self, context: TaskMiddlewareContext) -> None:
        """
        Emit new samples every :func:`stream_interval` until cancelled.
        """
        interval = stream_interval()
        while True:
            await asyncio.sleep(interval)
            await self._drain(context)

    async def _drain(self, context: TaskMiddlewareContext) -> None:
        """
        Read the sample log and emit whatever has not been emitted yet.

        The whole file is re-read and re-parsed each time rather than seeking
        to an offset: ``cpu_pct`` is a difference between consecutive rows, so
        a reader that started mid-file would get the first row of every batch
        wrong. The log is a few tens of bytes per second, so re-reading it is
        cheaper than being subtly wrong.
        """
        task = context.task
        path = f"{task.side_artifacts_dir}/{SAMPLES_FILE}"
        try:
            raw = await task.target.get_file(path)
        except Exception:
            return  # not written yet, or no sampler on this host

        rows = parse_samples(raw.decode("utf-8", "replace"))
        fresh = rows[self._emitted :]
        if not fresh:
            return
        self._emitted = len(rows)

        try:
            HorusContext.get_context().bus.emit(
                TaskResourceSampleEvent(
                    task_id=task.id,
                    task_name=task.name,
                    samples=fresh,
                )
            )
        except Exception as exc:
            horus_logger.log.debug(
                _("Could not emit resource samples for %(task_id)s: %(err)s")
                % {"task_id": task.id, "err": exc}
            )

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
