# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Unit tests for the resource-monitor middlewares: registration and that a run
emits a populated TaskResourceEvent.
"""

from typing import ClassVar

import pytest
from horus_builtin.executor.shell import ShellExecutor
from horus_builtin.runtime.command import CommandRuntime
from horus_builtin.target.local import LocalTarget
from horus_builtin.task.horus_task import HorusTask
from horus_runtime.context import HorusContext
from horus_runtime.event.base import BaseEvent
from horus_runtime.event.subscriber import BaseEventSubscriber
from horus_runtime.middleware.target_command import TargetCommandMiddleware
from horus_runtime.middleware.task import TaskMiddleware

from horus_resource_monitor.event.resource_event import TaskResourceEvent
from horus_resource_monitor.middleware.command_instrument import (
    ResourceCommandMiddleware,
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
