# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Unit tests for resource probes: which probe is chosen for which scope, and
that each one actually produces samples for a real task.
"""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import pytest
from horus_builtin.executor.python_exec import PythonExecExecutor
from horus_builtin.executor.shell import ShellExecutor
from horus_builtin.runtime.command import CommandRuntime
from horus_builtin.runtime.python import PythonFunctionRuntime
from horus_builtin.runtime.python_string import PythonCodeStringRuntime
from horus_builtin.target.local import LocalTarget
from horus_builtin.task.function import FunctionTask
from horus_builtin.task.horus_task import HorusTask
from horus_runtime.context import HorusContext
from horus_runtime.core.resources import (
    ContainerScope,
    InProcessScope,
    ProcessTreeScope,
    ResourceScope,
)
from horus_runtime.event.base import BaseEvent
from horus_runtime.event.subscriber import BaseEventSubscriber

from horus_resource_monitor.event.resource_event import TaskResourceSampleEvent
from horus_resource_monitor.probe import (
    BaseResourceProbe,
    ContainerProbe,
    InProcessProbe,
    ProcessTreeProbe,
    ShellSamplerProbe,
    select_probe,
)
from horus_resource_monitor.probe.container import parse_stats
from horus_resource_monitor.wrapper import (
    ATTR_ESTIMATED,
    ATTR_EXACT,
    SAMPLES_FILE,
    format_samples,
    parse_samples,
)


class _Remote(LocalTarget):
    """A target that reports it lives somewhere the orchestrator is not."""

    add_to_registry: ClassVar[bool] = False

    @property
    def location_id(self) -> str:
        """Not this machine."""
        return "ssh://elsewhere"


SAMPLED: list[TaskResourceSampleEvent] = []


class _SampleCollector(BaseEventSubscriber):
    """Test subscriber capturing TaskResourceSampleEvents."""

    add_to_registry: ClassVar[bool] = False
    subscriber_type: str = "probe_sample_collector"
    events: ClassVar[tuple[type[TaskResourceSampleEvent], ...]] = (
        TaskResourceSampleEvent,
    )

    def setup(self) -> None:
        """No setup needed."""

    def handle(self, event: BaseEvent) -> None:
        """Record the event."""
        assert isinstance(event, TaskResourceSampleEvent)
        SAMPLED.append(event)


def _rows(name: str) -> list[dict[str, Any]]:
    """Every sample emitted for the task called *name*."""
    return [r for e in SAMPLED if e.task_name == name for r in e.samples]


@pytest.mark.unit
class TestSelection:
    """The probe is chosen from the scope, never from the executor."""

    def test_probes_registered(self) -> None:
        """The built-in probes self-register via their entry point."""
        assert set(BaseResourceProbe.registry) >= {
            "process_tree",
            "shell_sampler",
            "in_process",
            "container",
        }

    def test_local_process_tree_uses_psutil(self, tmp_path: Path) -> None:
        """A tree we can see is walked directly, not sampled by a shell."""
        probe = select_probe(
            ProcessTreeScope(), LocalTarget(working_directory=str(tmp_path))
        )
        assert isinstance(probe, ProcessTreeProbe)

    def test_remote_process_tree_falls_back_to_the_shell(
        self, tmp_path: Path
    ) -> None:
        """
        Nothing local can reach another machine, so the on-host sampler
        wins by being the only candidate.
        """
        probe = select_probe(
            ProcessTreeScope(), _Remote(working_directory=str(tmp_path))
        )
        assert isinstance(probe, ShellSamplerProbe)

    def test_in_process_scope(self, tmp_path: Path) -> None:
        """In-process work gets the estimating probe."""
        probe = select_probe(
            InProcessScope(), LocalTarget(working_directory=str(tmp_path))
        )
        assert isinstance(probe, InProcessProbe)
        assert probe.attribution == ATTR_ESTIMATED

    def test_container_scope(self, tmp_path: Path) -> None:
        """Container work is measured by asking the container runtime."""
        probe = select_probe(
            ContainerScope(), LocalTarget(working_directory=str(tmp_path))
        )
        assert isinstance(probe, ContainerProbe)

    def test_unknown_scope_selects_nothing(self, tmp_path: Path) -> None:
        """
        A scope kind no probe understands degrades to no measurement, which
        must never be an error.
        """
        scope = ResourceScope(kind="quantum_annealer")
        target = LocalTarget(working_directory=str(tmp_path))
        assert select_probe(scope, target) is None

    def test_a_broken_probe_is_skipped(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A probe that raises while answering is simply not a candidate."""

        def boom(*_args: object, **_kwargs: object) -> bool:
            raise RuntimeError("nope")

        monkeypatch.setattr(ProcessTreeProbe, "supports", boom)
        probe = select_probe(
            ProcessTreeScope(), LocalTarget(working_directory=str(tmp_path))
        )
        assert isinstance(probe, ShellSamplerProbe)


@pytest.mark.unit
class TestEndToEnd:
    """Real tasks, real probes, real samples."""

    @pytest.mark.asyncio
    async def test_shell_task_is_measured_exactly(
        self,
        horus_context: HorusContext,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """
        A shell task on a local target is walked with psutil, so its samples
        are exact and its CSV lands in the side artifacts.
        """
        SAMPLED.clear()
        monkeypatch.setenv("HORUS_RESOURCE_STREAM_INTERVAL", "0.5")
        horus_context.bus.subscribe(_SampleCollector())

        task = HorusTask(
            id="shell-probe",
            name="shell-probe",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command="sleep 1.5"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await task.run()

        rows = _rows("shell-probe")
        assert rows, "a shell task must produce samples"
        assert all(r["attribution"] == ATTR_EXACT for r in rows)
        assert all(r["rss_kb"] > 0 for r in rows)

        csv = Path(task.side_artifacts_dir) / SAMPLES_FILE
        assert csv.exists()
        assert len(parse_samples(csv.read_text())) == len(rows)

    @pytest.mark.asyncio
    async def test_short_task_still_produces_a_sample(
        self, horus_context: HorusContext, tmp_path: Path
    ) -> None:
        """
        The regression that motivated the adaptive interval: a task shorter
        than the old one-second period reported nothing at all.
        """
        SAMPLED.clear()
        horus_context.bus.subscribe(_SampleCollector())

        task = HorusTask(
            id="blink",
            name="blink",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command="sleep 0.3"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await task.run()

        assert _rows("blink"), "a sub-second task must still be measured"

    @pytest.mark.asyncio
    async def test_python_function_task_is_estimated(
        self, horus_context: HorusContext, tmp_path: Path
    ) -> None:
        """
        A function task spawns nothing, so it is measured in-process and every
        sample says so rather than pretending to be the task's alone.
        """
        SAMPLED.clear()
        horus_context.bus.subscribe(_SampleCollector())

        def work() -> None:
            """Burn a little of everything."""
            _ = [object() for _ in range(10000)]

        task = FunctionTask(
            id="fn-probe",
            name="fn-probe",
            runtime=PythonFunctionRuntime(func=work),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await task.run()

        rows = _rows("fn-probe")
        assert rows, "an in-process task must still be measured"
        assert all(r["attribution"] == ATTR_ESTIMATED for r in rows)


@pytest.mark.unit
class TestShellSamplerProbe:
    """The fallback reads the on-host log and only hands over what is new."""

    @pytest.mark.asyncio
    async def test_drain_returns_only_new_rows(self) -> None:
        """A second drain must not repeat what the first already returned."""
        log = format_samples(
            [
                {"t": 1.0, "rss_kb": 10, "cpu_s": 0.0},
                {"t": 2.0, "rss_kb": 20, "cpu_s": 1.0},
            ]
        )
        probe = ShellSamplerProbe()
        probe._task = SimpleNamespace(  # type: ignore[assignment]
            side_artifacts_dir="/tmp/side",
            target=SimpleNamespace(
                get_file=_returns(log.encode("utf-8")),
            ),
        )

        first = await probe.drain()
        assert len(first) == 2
        assert await probe.drain() == []

    @pytest.mark.asyncio
    async def test_missing_log_is_not_an_error(self) -> None:
        """The log does not exist until the task has written it."""
        probe = ShellSamplerProbe()
        assert await probe.drain() == []

        probe._task = SimpleNamespace(  # type: ignore[assignment]
            side_artifacts_dir="/tmp/side",
            target=SimpleNamespace(get_file=_raises()),
        )
        assert await probe.drain() == []


def _returns(value: bytes) -> Any:
    """An async stub returning *value*."""

    async def stub(*_args: object, **_kwargs: object) -> bytes:
        return value

    return stub


def _raises() -> Any:
    """An async stub that always fails."""

    async def stub(*_args: object, **_kwargs: object) -> bytes:
        raise FileNotFoundError("nope")

    return stub


@pytest.mark.unit
class TestContainerProbe:
    """Container stats are read from the runtime, or not at all."""

    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ("12.5MiB / 7.7GiB 3.14%", (12.5 * 1024, 3.14)),
            ("1GiB / 2GiB 0.00%", (1024 * 1024, 0.0)),
            ("", None),
            ("garbage", None),
            ("12.5PiB / 1GiB 1%", None),
            ("MiB / 7.7GiB 3.14%", None),
        ],
    )
    def test_parse_stats(
        self, text: str, expected: tuple[float, float] | None
    ) -> None:
        """Docker's human-readable output is parsed, or refused cleanly."""
        assert parse_stats(text) == expected

    @pytest.mark.asyncio
    async def test_samples_the_container(self) -> None:
        """With an id, each sample is one query to the container runtime."""
        probe = ContainerProbe()
        await probe.start(
            _fake_task(b""), ContainerScope(container_id="deadbeef")
        )
        probe._task = _fake_task(b"64MiB / 2GiB 50.00%")

        await probe.sample_once()
        await probe.stop()

        rows = await probe.drain()
        assert rows and rows[0]["rss_kb"] == 64 * 1024
        assert rows[0]["attribution"] == ATTR_EXACT

    @pytest.mark.asyncio
    async def test_cidfile_is_read_from_the_target(self) -> None:
        """
        The id is not known when the probe starts, only once the runtime has
        written the cidfile.
        """
        probe = ContainerProbe()
        await probe.start(
            _fake_task(b"cafe1234"), ContainerScope(cidfile="/tmp/cid")
        )
        assert await probe._resolve_id() == "cafe1234"

    @pytest.mark.asyncio
    async def test_no_id_produces_nothing(self) -> None:
        """
        An unidentifiable container degrades to no samples, never to an
        exception that would take the task down with it.
        """
        probe = ContainerProbe()
        await probe.start(_fake_task(b""), ContainerScope())
        await probe.sample_once()
        await probe.stop()
        assert await probe.drain() == []


def _fake_task(payload: bytes) -> Any:
    """A stand-in task whose target answers every read with *payload*."""

    class _Proc:
        async def communicate(self) -> tuple[bytes, bytes]:
            return payload, b""

    async def run_command(cmd: str, **kwargs: object) -> _Proc:
        del cmd, kwargs
        return _Proc()

    return SimpleNamespace(
        id="fake",
        name="fake",
        side_artifacts_dir="/tmp/side",
        target=SimpleNamespace(
            get_file=_returns(payload) if payload else _raises(),
            run_command=run_command,
        ),
    )


@pytest.mark.unit
class TestPollingProbe:
    """Shared machinery: cadence, failure swallowing, cpu_pct."""

    def test_interval_starts_fast_then_settles(self) -> None:
        """
        Fast at the start so a short task is caught at all, slower afterwards
        so an hour-long one is not sampled 36,000 times.
        """
        probe = ProcessTreeProbe()
        assert probe.interval(0.0) < probe.interval(60.0)

    @pytest.mark.asyncio
    async def test_a_failing_sample_is_swallowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Measurement is never worth failing a task over."""
        probe = ProcessTreeProbe()

        async def boom() -> dict[str, Any]:
            raise RuntimeError("nope")

        monkeypatch.setattr(probe, "_sample", boom)
        await probe.sample_once()
        assert await probe.drain() == []

    def test_cpu_pct_is_derived_between_samples(self) -> None:
        """
        Cumulative CPU seconds differentiated over the gap; the first sample
        has no predecessor to compare with.
        """
        probe = ProcessTreeProbe()
        probe.record({"t": 100.0, "cpu_s": 1.0, "rss_kb": 1.0})
        probe.record({"t": 101.0, "cpu_s": 2.0, "rss_kb": 1.0})
        rows = probe._rows
        assert rows[0]["cpu_pct"] == 0.0
        assert rows[1]["cpu_pct"] == pytest.approx(100.0)

    @pytest.mark.asyncio
    async def test_the_loop_stops(self, tmp_path: Path) -> None:
        """A cancelled probe leaves no task running behind it."""
        probe = ProcessTreeProbe()
        task = HorusTask(
            id="loop",
            name="loop",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command="true"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await probe.start(task, ProcessTreeScope())
        await asyncio.sleep(0.05)
        await probe.stop()
        assert probe._loop is None


@pytest.mark.unit
class TestNeverBreaksTheTask:
    """Measurement failures must stay invisible to the task."""

    @pytest.mark.asyncio
    async def test_a_scope_that_raises_does_not_fail_the_task(
        self,
        horus_context: HorusContext,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An executor that cannot answer still gets to run."""
        del horus_context

        async def boom(*_args: object, **_kwargs: object) -> ResourceScope:
            raise RuntimeError("nope")

        monkeypatch.setattr(ShellExecutor, "resource_scope", boom)
        task = HorusTask(
            id="unmeasurable",
            name="unmeasurable",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command="true"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await task.run()

    @pytest.mark.asyncio
    async def test_an_unsupported_scope_measures_nothing(
        self,
        horus_context: HorusContext,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """No probe understands the scope, so the task runs unwatched."""
        SAMPLED.clear()
        horus_context.bus.subscribe(_SampleCollector())

        async def exotic(*_a: object, **_kw: object) -> ResourceScope:
            return ResourceScope(kind="quantum_annealer")

        monkeypatch.setattr(ShellExecutor, "resource_scope", exotic)
        task = HorusTask(
            id="exotic",
            name="exotic",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command="true"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await task.run()

        assert _rows("exotic") == []


@pytest.mark.unit
class TestSampleFormat:
    """Attribution survives the round-trip through the CSV."""

    def test_roundtrip(self) -> None:
        """What a probe emits is what a reader of the log gets back."""
        rows = [
            {
                "t": 1.5,
                "rss_kb": 2048.0,
                "cpu_s": 0.5,
                "attribution": ATTR_ESTIMATED,
                "io_read_b": 10.0,
                "io_write_b": 20.0,
            }
        ]
        parsed = parse_samples(format_samples(rows))
        assert parsed[0]["attribution"] == ATTR_ESTIMATED
        assert parsed[0]["io_read_b"] == 10.0
        assert parsed[0]["rss_kb"] == 2048.0

    def test_rows_without_the_column_are_exact(self) -> None:
        """
        Logs written before attribution existed came from a process tree,
        which was always exact.
        """
        parsed = parse_samples("epoch,rss_kb,cpu_s\n1,10,0.5\n")
        assert parsed[0]["attribution"] == ATTR_EXACT


@pytest.mark.unit
class TestInProcessProbeSamplesBlockedLoop:
    """
    The in-process probe must keep sampling while the event loop is blocked.

    Both in-process executors call user code *synchronously*, so the loop is
    unavailable for the whole task. A probe that waits on `asyncio.sleep` here
    wakes up only after the task is over and reports one sample of zero growth
    — an "estimated 0 MB" that reads like a measurement and is worse than
    reporting nothing at all. This is a regression test for that.
    """

    @pytest.mark.asyncio
    async def test_series_survives_a_blocked_event_loop(
        self, horus_context: HorusContext, tmp_path: Path
    ) -> None:
        """
        A task that blocks the loop for a few seconds still gets a series.
        """
        del horus_context  # fixture is required for the bus, not read here
        task = HorusTask(
            id="blocking",
            name="blocking",
            executor=PythonExecExecutor(),
            runtime=PythonCodeStringRuntime(
                code=(
                    "import time\n"
                    "block = bytearray(64 * 1024 * 1024)\n"
                    "start = time.time()\n"
                    "while time.time() - start < 2:\n"
                    "    pass\n"
                )
            ),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await task.run()

        csv = Path(task.side_artifacts_dir) / SAMPLES_FILE
        rows = parse_samples(csv.read_text())
        # More than the one taken at start: the thread kept working.
        assert len(rows) > 1, f"loop-blocked task produced {len(rows)} samples"
        assert {r["attribution"] for r in rows} == {ATTR_ESTIMATED}
        # The growth is the task's allocation, not the orchestrator's total.
        assert max(r["rss_kb"] for r in rows) > 32 * 1024
