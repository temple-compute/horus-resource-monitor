# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Event carrying a single task's measured resource usage.
"""

from horus_runtime.event.base import BaseEvent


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
