# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Probe lifecycle: start a probe around *every* executor, whatever it is.

Registered under ``horus.middleware.executor``, so it wraps ``_execute`` for
every executor without exception — which is the point. Instrumenting by
rewriting the command string only ever saw executors that call
``target.run_command``, silently missing containers (the workload reparents
under the container daemon) and in-process executors (no process is spawned at
all). Asking the executor where its work lives instead covers all three, and
covers executors that do not exist yet.

It also finishes before ``BaseExecutor.execute`` collects side artifacts, so
the sample log written here is picked up and uploaded by the existing
side-product path with no extra transfer.
"""

import asyncio
import contextlib
import os
from typing import Any

from horus_runtime.context import HorusContext, current_task_id
from horus_runtime.core.resources import ResourceScope
from horus_runtime.logging import horus_logger
from horus_runtime.middleware.executor import (
    ExecutorMiddleware,
    ExecutorMiddlewareContext,
)

from horus_resource_monitor.event.resource_event import TaskResourceSampleEvent
from horus_resource_monitor.i18n import tr as _
from horus_resource_monitor.probe.base import BaseResourceProbe, select_probe
from horus_resource_monitor.wrapper import (
    ATTR_EXACT,
    SAMPLES_FILE,
    format_samples,
)

#: Seconds between reads of the running task's samples.
STREAM_INTERVAL_ENV = "HORUS_RESOURCE_STREAM_INTERVAL"
DEFAULT_STREAM_INTERVAL = 5.0

#: Probe of each task currently in flight, keyed by task id. A module-level
#: map rather than middleware state because the other half of the lifecycle —
#: the pid of the spawned process — is discovered in a different middleware
#: chain entirely (see :mod:`.command_instrument`), which can only correlate
#: through the runtime's ``running_task`` context.
_ACTIVE: dict[str, BaseResourceProbe] = {}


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


def active_probe() -> BaseResourceProbe | None:
    """The probe watching the task running in this context, if any."""
    task_id = current_task_id()
    return _ACTIVE.get(task_id) if task_id is not None else None


def attach_pid(pid: int | None) -> None:
    """
    Give the running task's probe the pid of the process just spawned for it.
    """
    probe = active_probe()
    if probe is not None and pid is not None:
        probe.attach_pid(pid)


class ResourceProbeMiddleware(ExecutorMiddleware):
    """
    Run a probe for the duration of a task's execution.

    A fresh instance is created per execution (``AutoMiddleware
    .call_with_middleware`` instantiates the registry per context), so the
    state below is per-task and needs no keying.
    """

    _probe: BaseResourceProbe | None = None
    _poller: asyncio.Task[None] | None = None

    def __init__(self) -> None:
        """Start with no probe and no samples."""
        self._probe = None
        self._poller = None
        self._rows: list[dict[str, Any]] = []

    async def before(self, context: ExecutorMiddlewareContext) -> None:
        """
        Ask the executor where its work lives, and start watching it.

        Any failure here is swallowed: a task must run whether or not anyone
        is able to measure it.
        """
        try:
            scope = await context.executor.resource_scope(context.task)
            probe = select_probe(scope, context.task.target)
            if probe is None:
                self._warn_unmeasured(context, scope)
                return
            self._warn_if_approximate(context, scope, probe)
            await probe.start(context.task, scope)
        except Exception as exc:
            self._warn(context, exc)
            return
        self._probe = probe
        _ACTIVE[context.task.id] = probe
        self._poller = asyncio.create_task(self._stream(context))

    async def after(self, context: ExecutorMiddlewareContext) -> None:
        """
        Stop the probe, emit the tail of the series and write the sample log.

        Called from the base ``wrap``'s ``finally``, so this runs for a failed
        task too — the samples leading up to a failure are usually the
        interesting ones.
        """
        probe = self._probe
        if probe is None:
            return
        _ACTIVE.pop(context.task.id, None)
        try:
            await self._stop_poller()
            await probe.stop()
            await self._drain(context)
            await self._write_log(context, probe)
        except Exception as exc:
            self._warn(context, exc)
        finally:
            self._probe = None

    async def _stop_poller(self) -> None:
        """Cancel the background poller and wait for it to unwind."""
        if self._poller is None:
            return
        self._poller.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._poller
        self._poller = None

    async def _stream(self, context: ExecutorMiddlewareContext) -> None:
        """Emit whatever the probe has collected, until cancelled."""
        interval = stream_interval()
        while True:
            await asyncio.sleep(interval)
            await self._drain(context)

    async def _drain(self, context: ExecutorMiddlewareContext) -> None:
        """Take the probe's new samples, keep them, and emit them."""
        if self._probe is None:
            return
        rows = await self._probe.drain()
        if not rows:
            return
        self._rows.extend(rows)
        try:
            HorusContext.get_context().bus.emit(
                TaskResourceSampleEvent(
                    task_id=context.task.id,
                    task_name=context.task.name,
                    samples=rows,
                )
            )
        except Exception as exc:
            horus_logger.log.debug(
                _("Could not emit resource samples for %(task_id)s: %(err)s")
                % {"task_id": context.task.id, "err": exc}
            )

    async def _write_log(
        self, context: ExecutorMiddlewareContext, probe: BaseResourceProbe
    ) -> None:
        """
        Write the series into the task's side-artifacts directory.

        Skipped for probes whose samples are written on the host in the first
        place: writing them back would only overwrite the original with a copy.
        """
        if probe.writes_own_log or not self._rows:
            return
        task = context.task
        await task.target.put_file(
            format_samples(self._rows).encode("utf-8"),
            f"{task.side_artifacts_dir}/{SAMPLES_FILE}",
        )

    def _warn(
        self, context: ExecutorMiddlewareContext, exc: Exception
    ) -> None:
        """Report a probe failure without letting it reach the task."""
        horus_logger.log.debug(
            _("Resource probe failed for task %(task_id)s: %(err)s")
            % {"task_id": context.task.id, "err": exc}
        )

    def _warn_unmeasured(
        self, context: ExecutorMiddlewareContext, scope: ResourceScope
    ) -> None:
        """Tell the developer/user that this task will run unmeasured."""
        horus_logger.log.warning(
            _(
                "No resource probe supports scope %(scope)s declared by "
                "executor %(executor)s; task %(task_id)s will run "
                "unmeasured. This executor may not have dedicated "
                "resource-monitoring support yet."
            )
            % {
                "scope": scope.kind,
                "executor": context.executor.kind,
                "task_id": context.task.id,
            }
        )

    def _warn_if_approximate(
        self,
        context: ExecutorMiddlewareContext,
        scope: ResourceScope,
        probe: BaseResourceProbe,
    ) -> None:
        """Tell the developer/user when the measurement is an estimate."""
        if probe.attribution == ATTR_EXACT:
            return
        horus_logger.log.warning(
            _(
                "Resource usage for task %(task_id)s (executor "
                "%(executor)s, scope %(scope)s) is approximate — measured "
                "via %(probe)s, not exact for this task alone. This "
                "executor may not have dedicated resource-monitoring "
                "support yet."
            )
            % {
                "task_id": context.task.id,
                "executor": context.executor.kind,
                "scope": scope.kind,
                "probe": probe.kind,
            }
        )
