# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Probe lifecycle: start a probe around *every* executor, whatever it is.

The same middleware reports the machine a task runs on, once, as soon as it
is known: right away for work on this machine, and for a remote target as
soon as the wrapped command has written its snapshot on the host.
"""

import asyncio
import contextlib
import os
import uuid
from typing import Any

from horus_runtime.context import HorusContext, current_task_id
from horus_runtime.core.resources import InProcessScope, ResourceScope
from horus_runtime.logging import horus_logger
from horus_runtime.middleware.executor import (
    ExecutorMiddleware,
    ExecutorMiddlewareContext,
)

from horus_resource_monitor.event.resource_event import (
    TaskHostEvent,
    TaskResourceSampleEvent,
)
from horus_resource_monitor.host import (
    HOST_FILE,
    local_host_info,
    parse_host_info,
    summarise_host,
)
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

#: Probe of each task currently in flight, keyed by task id.
_ACTIVE: dict[str, BaseResourceProbe] = {}

#: Snapshot token of each remote task still waiting for its host snapshot,
#: keyed by task id.
_HOST_TOKENS: dict[str, str] = {}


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


def host_token() -> str | None:
    """
    The token the running task's command should stamp its host snapshot
    with, or ``None`` when no snapshot is wanted from the command.
    """
    task_id = current_task_id()
    return _HOST_TOKENS.get(task_id) if task_id is not None else None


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
    _host_token: str | None = None

    def __init__(self) -> None:
        """Start with no probe and no samples."""
        self._probe = None
        self._poller = None
        self._host_token = None
        self._rows: list[dict[str, Any]] = []

    async def before(self, context: ExecutorMiddlewareContext) -> None:
        """
        Ask the executor where its work lives, report the machine, and start
        watching it.

        Any failure here is swallowed: a task must run whether or not anyone
        is able to measure it.
        """
        try:
            scope = await context.executor.resource_scope(context.task)
        except Exception as exc:
            self._warn(context, exc)
            return
        await self._start_host(context, scope)
        await self._start_probe(context, scope)
        if self._probe is not None or self._host_token is not None:
            self._poller = asyncio.create_task(self._stream(context))

    async def _start_host(
        self, context: ExecutorMiddlewareContext, scope: ResourceScope
    ) -> None:
        """
        Report this machine now when the work runs here; otherwise ask the
        command wrapper for a snapshot taken on the host.
        """
        task = context.task
        try:
            local = (
                isinstance(scope, InProcessScope)
                or task.target.is_orchestrator_local
            )
            if not local:
                self._host_token = uuid.uuid4().hex
                _HOST_TOKENS[task.id] = self._host_token
                return
            directory = task.working_dir
            if not os.path.isdir(directory):
                directory = os.getcwd()
            self._emit_host(context, await local_host_info(directory))
        except Exception as exc:
            self._warn(context, exc)

    async def _start_probe(
        self, context: ExecutorMiddlewareContext, scope: ResourceScope
    ) -> None:
        """Select a probe for *scope* and start it."""
        try:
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

    async def after(self, context: ExecutorMiddlewareContext) -> None:
        """
        Stop the probe, emit the tail of the series and write the sample log.

        Called from the base ``wrap``'s ``finally``, so this runs for a failed
        task too — the samples leading up to a failure are usually the
        interesting ones.
        """
        _HOST_TOKENS.pop(context.task.id, None)
        try:
            await self._stop_poller()
            # A task shorter than one polling tick never had its snapshot
            # read.
            await self._check_host(context)
        except Exception as exc:
            self._warn(context, exc)
        self._host_token = None
        probe = self._probe
        if probe is None:
            return
        _ACTIVE.pop(context.task.id, None)
        try:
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
        """
        Emit whatever the probe has collected, and the host snapshot once it
        exists, until cancelled.
        """
        interval = stream_interval()
        while True:
            await asyncio.sleep(interval)
            await self._drain(context)
            await self._check_host(context)

    async def _check_host(self, context: ExecutorMiddlewareContext) -> None:
        """Report the remote host once the wrapper has written its snapshot."""
        token = self._host_token
        if token is None:
            return
        task = context.task
        try:
            raw = await task.target.get_file(f"{task.working_dir}/{HOST_FILE}")
        except Exception:
            return  # not written yet: the job may still be queued
        info = parse_host_info(raw.decode("utf-8", "replace"), token)
        if info is None:
            return  # an earlier attempt's snapshot
        self._host_token = None
        _HOST_TOKENS.pop(task.id, None)
        self._emit_host(context, info)

    def _emit_host(
        self, context: ExecutorMiddlewareContext, info: dict[str, Any] | None
    ) -> None:
        """Emit a :class:`TaskHostEvent`, swallowing any failure."""
        if info is None:
            return
        task = context.task
        try:
            HorusContext.get_context().bus.emit(
                TaskHostEvent(
                    task_id=task.id,
                    task_name=task.name,
                    data=info,
                    message=_("Task %(task_name)s on %(host)s: %(summary)s")
                    % {
                        "task_name": task.name,
                        "host": info.get("hostname", "?"),
                        "summary": summarise_host(info),
                    },
                )
            )
        except Exception as exc:
            horus_logger.log.debug(
                _("Could not emit host info for %(task_id)s: %(err)s")
                % {"task_id": task.id, "err": exc}
            )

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
