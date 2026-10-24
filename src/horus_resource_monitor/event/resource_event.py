# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Events carrying a task's measured resource usage.
"""

from typing import Any

from horus_runtime.event.base import BaseEvent
from horus_runtime.logging import LoggerLevel
from pydantic import Field


class TaskResourceEvent(BaseEvent):
    """
    Emitted once per task with its resource metrics in ``data``.

    Metric keys (present when measured): ``wall_s``, ``user_s``, ``system_s``,
    ``cpu_pct``, ``peak_rss_kb``, ``fs_inputs``, ``fs_outputs``,
    ``gpu_mem_mb_peak``, ``gpu_util_pct_peak``.
    """

    event_type: str = "task_resource_event"

    task_id: str | None = None
    task_name: str


class TaskHostEvent(BaseEvent):
    """
    Emitted once per task attempt, as soon as it has a machine: what that
    machine is, and how much of it the task was given.

    ``data`` is :func:`~horus_resource_monitor.host.parse_host_info`'s dict;
    every key is optional: ``hostname``, ``os``, ``arch``, ``cpu_model``,
    ``cpus_host``, ``cpus_allocated``, ``mem_total_mb``, ``mem_limit_mb``,
    ``disk_free_mb``, ``gpus`` (``index``, ``name``, ``memory_mb``,
    ``uuid``), ``gpu_driver`` and ``slurm``.
    """

    event_type: str = "task_host_event"

    task_id: str | None = None
    task_name: str


class TaskResourceSampleEvent(BaseEvent):
    """
    Emitted repeatedly *while* a task runs, with a batch of new samples.

    Each entry of :attr:`samples` is one row of the task's sample log as
    returned by :func:`~horus_resource_monitor.wrapper.parse_samples`:
    ``t`` (epoch seconds), ``rss_kb``, ``cpu_s``, ``cpu_pct``, and
    ``gpu_mem_mb`` / ``gpu_util_pct`` when a GPU is present.

    Batched rather than one event per sample: consumers typically forward
    these over the network, and a per-sample event would multiply that traffic
    by the sampling rate for no extra information.
    """

    event_type: str = "task_resource_sample_event"
    level: LoggerLevel = "DEBUG"

    task_id: str | None = None
    task_name: str
    samples: list[dict[str, Any]] = Field(default_factory=list)
