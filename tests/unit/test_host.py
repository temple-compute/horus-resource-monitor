# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Unit tests for the host snapshot: the parser, the real script on this
machine, and when the middleware reports it.
"""

import os
import platform
import subprocess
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

from horus_resource_monitor.event.resource_event import TaskHostEvent
from horus_resource_monitor.host import (
    HOST_FILE,
    host_file_command,
    host_script,
    local_host_info,
    parse_host_info,
    summarise_host,
)
from horus_resource_monitor.wrapper import wrap_command

GIB = 1024**3

# A Slurm step on cgroup v2: the leaf has no limit, the job cgroup does.
SLURM_NODE = f"""\
token=abc
hostname=gpu-node-3
os=Linux 6.8.0-45-generic
arch=x86_64
cpu_model=AMD EPYC 7763 64-Core Processor
cpus_host=128
cpus_affinity=16
mem_total_kb={512 * 1024 * 1024}
mem_total_b=
cg_mem_max=max
cg_cpu_max=max 100000
cg_mem_max={64 * GIB}
cg_cpu_max=max 100000
disk_free_kb=2097152
gpu=0, NVIDIA A100-SXM4-80GB, 81920, GPU-aaa, 550.54.15
gpu=1, NVIDIA A100-SXM4-80GB, 81920, GPU-bbb, 550.54.15
gpu=2, NVIDIA A100-SXM4-80GB, 81920, GPU-ccc, 550.54.15
cuda_visible_devices=1,2
SLURM_JOB_ID=4242
SLURM_JOB_PARTITION=gpu
SLURM_CPUS_PER_TASK=16
SLURM_MEM_PER_NODE=65536
"""


@pytest.mark.unit
class TestParseHostInfo:
    """parse_host_info reads what the task was given, not just the host."""

    def test_slurm_job_on_a_gpu_node(self) -> None:
        """Tightest limit up the chain, affinity, visible GPUs, Slurm."""
        info = parse_host_info(SLURM_NODE, "abc")
        assert info is not None
        assert info["hostname"] == "gpu-node-3"
        assert info["cpus_host"] == 128
        assert info["cpus_allocated"] == 16
        assert info["mem_total_mb"] == 512 * 1024
        assert info["mem_limit_mb"] == 64 * 1024
        assert info["disk_free_mb"] == 2048
        assert [g["index"] for g in info["gpus"]] == [1, 2]
        assert info["gpus"][0]["memory_mb"] == 81920
        assert info["gpu_driver"] == "550.54.15"
        assert info["slurm"] == {
            "job_id": "4242",
            "partition": "gpu",
            "cpus_per_task": 16,
            "mem_per_node_mb": 65536,
        }

    def test_another_attempts_snapshot_is_ignored(self) -> None:
        """A token mismatch means a stale file, not this attempt's."""
        assert parse_host_info(SLURM_NODE, "other") is None

    def test_cpu_quota_caps_the_affinity(self) -> None:
        """A cgroup quota of 1.5 cores beats 4 CPUs of affinity."""
        info = parse_host_info(
            "cpus_host=16\ncpus_affinity=4\ncg_cpu_max=150000 100000\n"
        )
        assert info == {"cpus_host": 16, "cpus_allocated": 1.5}

    def test_cgroup_v1_unlimited_is_no_limit(self) -> None:
        """v1 spells "unlimited" as a number far above the host's RAM."""
        info = parse_host_info(
            "mem_total_kb=1048576\ncg_mem_max=9223372036854771712\n"
        )
        assert info == {"mem_total_mb": 1024}

    def test_macos(self) -> None:
        """No /proc: RAM comes from sysctl in bytes."""
        info = parse_host_info(f"mem_total_kb=\nmem_total_b={16 * GIB}\n")
        assert info == {"mem_total_mb": 16 * 1024}

    def test_gpus_selected_by_uuid(self) -> None:
        """CUDA_VISIBLE_DEVICES may name GPUs by UUID prefix."""
        text = SLURM_NODE.replace(
            "cuda_visible_devices=1,2", "cuda_visible_devices=GPU-cc"
        )
        info = parse_host_info(text)
        assert info is not None
        assert [g["index"] for g in info["gpus"]] == [2]

    def test_empty_cuda_visible_devices_means_no_gpus(self) -> None:
        """Set but empty hides every GPU."""
        text = SLURM_NODE.replace("cuda_visible_devices=1,2", "")
        text += "cuda_visible_devices=\n"
        info = parse_host_info(text)
        assert info is not None
        assert "gpus" not in info

    def test_unmatched_cuda_visible_devices_keeps_all(self) -> None:
        """Renumbered by device cgroups: show what the job can see."""
        text = SLURM_NODE.replace(
            "cuda_visible_devices=1,2", "cuda_visible_devices=7"
        )
        info = parse_host_info(text)
        assert info is not None
        assert len(info["gpus"]) == 3

    def test_garbage_is_nothing(self) -> None:
        """Nothing usable reads as no snapshot at all."""
        assert parse_host_info("") is None
        assert parse_host_info("cpus_host=lots\ngpu=broken\nnoise") is None

    def test_summary(self) -> None:
        """One line: GPUs, then CPUs, then memory."""
        info = parse_host_info(SLURM_NODE)
        assert info is not None
        assert summarise_host(info) == (
            "2 x NVIDIA A100-SXM4-80GB, 16 of 128 CPUs, 64 GB of 512 GB RAM"
        )
        assert summarise_host({"cpus_host": 8, "mem_total_mb": 512}) == (
            "8 CPUs, 512 MB RAM"
        )


@pytest.mark.unit
class TestScriptOnThisMachine:
    """The real script, run here, describes this machine."""

    def test_snapshot_matches_the_machine(self, tmp_path: Path) -> None:
        """Host name and CPU count agree with Python's view."""
        out = subprocess.run(
            ["sh", "-c", host_script(tmp_path.as_posix())],
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
        info = parse_host_info(out.stdout)
        assert info is not None
        assert info["hostname"] == platform.node()
        assert info["cpus_host"] == os.cpu_count()
        assert info["cpus_allocated"] <= info["cpus_host"]
        assert info["mem_total_mb"] > 0
        assert info["disk_free_mb"] > 0

    def test_wrapper_writes_a_stamped_snapshot(self, tmp_path: Path) -> None:
        """The wrapped command leaves this attempt's snapshot behind."""
        script = wrap_command("true", tmp_path.as_posix(), host_token="t1")
        subprocess.run(["sh", "-c", script], timeout=30, check=True)
        text = (tmp_path / HOST_FILE).read_text()
        assert parse_host_info(text, "t1") is not None
        assert not (tmp_path / f"{HOST_FILE}.tmp").exists()

    def test_no_token_no_snapshot(self, tmp_path: Path) -> None:
        """Without a token the wrapper writes no snapshot."""
        script = wrap_command("true", tmp_path.as_posix())
        subprocess.run(["sh", "-c", script], timeout=30, check=True)
        assert not (tmp_path / HOST_FILE).exists()

    def test_snapshot_never_breaks_the_command(self, tmp_path: Path) -> None:
        """An unwritable directory costs the snapshot, not the task."""
        missing = (tmp_path / "gone").as_posix()
        script = host_file_command(missing, "t") + "exit 3"
        result = subprocess.run(["sh", "-c", script], timeout=30, check=False)
        assert result.returncode == 3

    @pytest.mark.asyncio
    async def test_local_snapshot(self, tmp_path: Path) -> None:
        """The orchestrator-side path runs the same script."""
        info = await local_host_info(tmp_path.as_posix())
        assert info is not None
        assert info["cpus_host"] == os.cpu_count()


class _Remote(LocalTarget):
    """A target that reports it lives somewhere the orchestrator is not."""

    add_to_registry: ClassVar[bool] = False

    @property
    def location_id(self) -> str:
        """Not this machine."""
        return "ssh://elsewhere"


HOSTS: list[TaskHostEvent] = []


class _HostCollector(BaseEventSubscriber):
    """Test subscriber capturing TaskHostEvents."""

    add_to_registry: ClassVar[bool] = False
    subscriber_type: str = "test_host_collector"
    events: ClassVar[tuple[type[TaskHostEvent], ...]] = (TaskHostEvent,)

    def setup(self) -> None:
        """No setup needed."""

    def handle(self, event: BaseEvent) -> None:
        """Record the event."""
        assert isinstance(event, TaskHostEvent)
        HOSTS.append(event)


def _hosts(name: str) -> list[TaskHostEvent]:
    """Every host event emitted for the task called *name*."""
    return [e for e in HOSTS if e.task_name == name]


@pytest.fixture
def collect(horus_context: HorusContext) -> None:
    """Start each test with an empty capture list and a subscriber."""
    HOSTS.clear()
    horus_context.bus.subscribe(_HostCollector())


@pytest.mark.unit
@pytest.mark.usefixtures("collect")
class TestHostEvent:
    """One event per task, as soon as the machine is known."""

    @pytest.mark.asyncio
    async def test_local_task_reports_before_the_command(
        self, tmp_path: Path
    ) -> None:
        """On this machine the snapshot goes out before the task starts."""
        started = tmp_path / "started"
        task = HorusTask(
            id="local",
            name="local",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command=f"date +%s.%N > {started}"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await task.run()

        events = _hosts("local")
        assert len(events) == 1
        assert events[0].task_id == "local"
        assert events[0].data["hostname"] == platform.node()
        assert events[0].timestamp.timestamp() <= float(started.read_text())

    @pytest.mark.asyncio
    async def test_in_process_task_is_reported(self, tmp_path: Path) -> None:
        """No command runs at all, and the machine is still reported."""
        task = HorusTask(
            id="inproc",
            name="inproc",
            executor=PythonExecExecutor(),
            runtime=PythonCodeStringRuntime(code="x = 1\n"),
            target=LocalTarget(working_directory=str(tmp_path)),
        )
        await task.run()
        assert len(_hosts("inproc")) == 1

    @pytest.mark.asyncio
    async def test_remote_task_reports_while_running(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        On a remote target the snapshot comes from the host, and is reported
        on a polling tick while the task is still running.
        """
        monkeypatch.setenv("HORUS_RESOURCE_STREAM_INTERVAL", "0.2")
        ended = tmp_path / "ended"
        task = HorusTask(
            id="remote",
            name="remote",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command=f"sleep 2; date +%s.%N > {ended}"),
            target=_Remote(working_directory=str(tmp_path)),
        )
        await task.run()

        events = _hosts("remote")
        assert len(events) == 1
        assert events[0].timestamp.timestamp() < float(ended.read_text())
        assert (Path(task.working_dir) / HOST_FILE).exists()

    @pytest.mark.asyncio
    async def test_short_remote_task_is_reported_at_the_end(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Done before the first tick: the last check still finds it."""
        monkeypatch.setenv("HORUS_RESOURCE_STREAM_INTERVAL", "60")
        task = HorusTask(
            id="quick",
            name="quick",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command="true"),
            target=_Remote(working_directory=str(tmp_path)),
        )
        await task.run()
        assert len(_hosts("quick")) == 1

    @pytest.mark.asyncio
    async def test_unmeasured_task_is_still_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No probe understands the scope; the machine is still known."""

        async def exotic(*_a: object, **_kw: object) -> ResourceScope:
            return ResourceScope(kind="quantum_annealer")

        monkeypatch.setattr(ShellExecutor, "resource_scope", exotic)
        task = HorusTask(
            id="exotic",
            name="exotic",
            executor=ShellExecutor(),
            runtime=CommandRuntime(command="true"),
            target=_Remote(working_directory=str(tmp_path)),
        )
        await task.run()
        assert len(_hosts("exotic")) == 1
