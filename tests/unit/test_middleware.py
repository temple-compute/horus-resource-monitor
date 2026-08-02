# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Unit tests for the resource-monitor middlewares: registration and that a run
emits a populated TaskResourceEvent.
"""

from pathlib import Path
from typing import ClassVar

import pytest
from horus_builtin.executor.python_exec import PythonExecExecutor
from horus_builtin.executor.shell import ShellExecutor
from horus_builtin.runtime.command import CommandRuntime
from horus_builtin.runtime.python_string import PythonCodeStringRuntime
from horus_builtin.target.local import LocalTarget
from horus_builtin.task.horus_task import HorusTask
from horus_runtime.context import HorusContext
from horus_runtime.core.resources import ResourceScope
from horus_runtime.event.base import BaseEvent
from horus_runtime.event.subscriber import BaseEventSubscriber
from horus_runtime.logging import horus_logger
from horus_runtime.middleware.executor import (
    ExecutorMiddleware,
    ExecutorMiddlewareContext,
)
from horus_runtime.middleware.target_command import TargetCommandMiddleware
from horus_runtime.middleware.task import TaskMiddleware

from horus_resource_monitor.event.resource_event import (
    TaskResourceEvent,
    TaskResourceSampleEvent,
)
from horus_resource_monitor.middleware.command_instrument import (
    ResourceCommandMiddleware,
)
from horus_resource_monitor.middleware.executor_probe import (
    DEFAULT_STREAM_INTERVAL,
    ResourceProbeMiddleware,
    stream_interval,
)
from horus_resource_monitor.middleware.task_resources import (
    TaskResourceMiddleware,
)


@pytest.mark.unit
class TestRegistration:
    """The middlewares self-register via their entry points."""

    def test_command_middleware_registered(self) -> None:
        """
        ResourceCommandMiddleware is in the target_command registry.
        """
        assert ResourceCommandMiddleware in TargetCommandMiddleware.registry

    def test_task_middleware_registered(self) -> None:
        """
        TaskResourceMiddleware is in the task registry.
        """
        assert TaskResourceMiddleware in TaskMiddleware.registry

    def test_executor_middleware_registered(self) -> None:
        """
        ResourceProbeMiddleware is in the executor registry, which is what
        makes every executor measurable and not just the ones that shell out.
        """
        assert ResourceProbeMiddleware in ExecutorMiddleware.registry


CAPTURED: list[TaskResourceEvent] = []


class _Collector(BaseEventSubscriber):
    """Test subscriber capturing TaskResourceEvents."""

    add_to_registry: ClassVar[bool] = False
    subscriber_type: str = "test_collector"
    events: ClassVar[tuple[type[TaskResourceEvent], ...]] = (
        TaskResourceEvent,
    )

    def setup(self) -> None:
        """No setup needed."""

    def handle(self, event: BaseEvent) -> None:
        """Record the event."""
        assert isinstance(event, TaskResourceEvent)
        CAPTURED.append(event)


@pytest.mark.unit
class TestEmission:
    """Running a task emits a populated TaskResourceEvent."""

    @pytest.mark.asyncio
    async def test_run_emits_resource_event(
        self, horus_context: HorusContext, tmp_path: object
    ) -> None:
        """
        An echo task run end-to-end emits one TaskResourceEvent whose data has
        at least a wall time (from GNU time or the fallback timer).
        """
        CAPTURED.clear()
        horus_context.bus.subscribe(_Collector())

        task = HorusTask(
            id="probe",
            name="probe",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command="echo hello"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await task.run()

        events = [e for e in CAPTURED if e.task_name == "probe"]
        assert len(events) == 1
        assert "wall_s" in events[0].data


SAMPLED: list[TaskResourceSampleEvent] = []


class _SampleCollector(BaseEventSubscriber):
    """Test subscriber capturing TaskResourceSampleEvents."""

    add_to_registry: ClassVar[bool] = False
    subscriber_type: str = "test_sample_collector"
    events: ClassVar[tuple[type[TaskResourceSampleEvent], ...]] = (
        TaskResourceSampleEvent,
    )

    def setup(self) -> None:
        """No setup needed."""

    def handle(self, event: BaseEvent) -> None:
        """Record the event."""
        assert isinstance(event, TaskResourceSampleEvent)
        SAMPLED.append(event)


@pytest.mark.unit
class TestStreamInterval:
    """The polling period is env-configurable but always sane."""

    @pytest.mark.parametrize("value", ["", "nope", "0", "-2"])
    def test_bad_values_fall_back(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        """Unparseable or non-positive periods fall back to the default."""
        monkeypatch.setenv("HORUS_RESOURCE_STREAM_INTERVAL", value)
        assert stream_interval() == DEFAULT_STREAM_INTERVAL


@pytest.mark.unit
class TestSampleStreaming:
    """A running task streams samples, and the poller stops with the task."""

    @pytest.mark.asyncio
    async def test_run_streams_samples(
        self,
        horus_context: HorusContext,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        A task that runs for a couple of seconds emits sample events *while*
        it runs, and the final drain leaves no unemitted rows behind.
        """
        SAMPLED.clear()
        monkeypatch.setenv("HORUS_RESOURCE_STREAM_INTERVAL", "1")
        horus_context.bus.subscribe(_SampleCollector())

        task = HorusTask(
            id="streamer",
            name="streamer",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command="sleep 3.5"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await task.run()

        events = [e for e in SAMPLED if e.task_name == "streamer"]
        assert len(events) > 1, "expected samples during the run, not just one"
        rows = [row for e in events for row in e.samples]
        assert rows and all("rss_kb" in r for r in rows)
        # Batches must not overlap: each drain emits only what is new.
        assert len({r["t"] for r in rows}) == len(rows)

    @pytest.mark.asyncio
    async def test_poller_is_stopped_after_the_task(
        self,
        horus_context: HorusContext,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        The background poller is cancelled when the task ends, or it would
        outlive the run and keep reading a dead target.
        """
        del horus_context
        monkeypatch.setenv("HORUS_RESOURCE_STREAM_INTERVAL", "0.1")
        middleware = ResourceProbeMiddleware()
        executor = ShellExecutor()
        task = HorusTask(
            id="stopper",
            name="stopper",
            executor=executor,
            runtime=CommandRuntime(command="true"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        context = ExecutorMiddlewareContext(executor=executor, task=task)

        await middleware.before(context)
        assert middleware._poller is not None
        await middleware.after(context)
        assert middleware._poller is None
        assert middleware._probe is None


@pytest.mark.unit
class TestUnsupportedScopeWarnings:
    """A developer/user is told when measurement isn't fully supported."""

    @pytest.mark.asyncio
    async def test_no_matching_probe_warns(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        An executor whose scope no probe understands runs unmeasured, and
        that fact is logged at warning level, not swallowed silently.
        """
        warnings: list[str] = []
        monkeypatch.setattr(
            horus_logger.log,
            "warning",
            warnings.append,
        )

        executor = ShellExecutor()

        async def exotic(*_a: object, **_kw: object) -> ResourceScope:
            return ResourceScope(kind="quantum_annealer")

        monkeypatch.setattr(ShellExecutor, "resource_scope", exotic)
        task = HorusTask(
            id="exotic",
            name="exotic",
            executor=executor,
            runtime=CommandRuntime(command="true"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        context = ExecutorMiddlewareContext(executor=executor, task=task)

        middleware = ResourceProbeMiddleware()
        await middleware.before(context)

        assert middleware._probe is None
        assert any("quantum_annealer" in w for w in warnings)
        assert any("shell" in w for w in warnings)

    @pytest.mark.asyncio
    async def test_estimated_probe_warns(
        self,
        horus_context: HorusContext,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        An in-process executor is measured, but only as an estimate — that
        distinction is surfaced too, not just stamped quietly into the data.
        """
        del horus_context
        warnings: list[str] = []
        monkeypatch.setattr(
            horus_logger.log,
            "warning",
            warnings.append,
        )

        executor = PythonExecExecutor()
        task = HorusTask(
            id="estimated",
            name="estimated",
            executor=executor,
            runtime=PythonCodeStringRuntime(code="pass"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        context = ExecutorMiddlewareContext(executor=executor, task=task)

        middleware = ResourceProbeMiddleware()
        await middleware.before(context)
        try:
            assert any("approximate" in w for w in warnings)
            assert any("in_process" in w for w in warnings)
        finally:
            await middleware.after(context)
