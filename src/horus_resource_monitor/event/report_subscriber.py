# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Aggregates per-task resource events into a report.

Prints a summary table when the workflow finishes and writes a JSON report to
``$HORUS_RESOURCE_REPORT`` (default ``./horus_resource_report.json``). An
``atexit`` backstop guarantees the file is written even for a single-task run
with no enclosing workflow.
"""

import atexit
import json
import os
from typing import Any, ClassVar

from horus_builtin.event.workflow_event import HorusWorkflowEvent
from horus_runtime.event.base import BaseEvent
from horus_runtime.event.subscriber import BaseEventSubscriber, EventFilterType
from horus_runtime.logging import horus_logger
from pydantic import PrivateAttr

from horus_resource_monitor.event.resource_event import TaskResourceEvent

DEFAULT_REPORT_PATH = "horus_resource_report.json"


class ResourceReportSubscriber(BaseEventSubscriber):
    """
    Collect ``TaskResourceEvent``s and emit a report at workflow end.
    """

    subscriber_type: str = "resource_report"
    events: ClassVar[EventFilterType] = (TaskResourceEvent, HorusWorkflowEvent)

    _records: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _written: bool = PrivateAttr(default=False)

    def setup(self) -> None:
        """
        Register an atexit backstop so the report is always flushed.
        """
        atexit.register(self._write_report)

    def handle(self, event: BaseEvent) -> None:
        """
        Collect task metrics; write the report when the workflow ends.
        """
        if isinstance(event, TaskResourceEvent):
            self._records.append(
                {
                    "task_id": event.task_id,
                    "task_name": event.task_name,
                    **event.data,
                }
            )
        elif isinstance(event, HorusWorkflowEvent):
            self._write_report()

    def _report_path(self) -> str:
        """
        Resolve the JSON report destination.
        """
        return os.environ.get("HORUS_RESOURCE_REPORT", DEFAULT_REPORT_PATH)

    def _write_report(self) -> None:
        """
        Render the summary table and write the JSON report (once).
        """
        if self._written or not self._records:
            return
        self._written = True
        self._log_table()
        path = self._report_path()
        try:
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(self._records, fh, indent=2)
        except OSError as exc:
            horus_logger.log.warning(
                "Could not write resource report to {}: {}", path, exc
            )
        else:
            horus_logger.log.info("Resource report written to {}", path)

    def _log_table(self) -> None:
        """
        Log an aligned summary table. Disk-I/O and GPU columns are shown only
        when some task actually reported them (the OS may not measure I/O —
        macOS never populates block-I/O counters, so those columns would
        otherwise be a misleading wall of zeros).
        """
        has_io = any(
            r.get("fs_inputs", 0.0) or r.get("fs_outputs", 0.0)
            for r in self._records
        )
        has_gpu = any("gpu_mem_mb_peak" in r for r in self._records)
        header = f"{'TASK':<24} {'WALL(s)':>9} {'RAM(MB)':>9} {'CPU%':>6}"
        if has_io:
            header += f" {'IO_R':>8} {'IO_W':>8}"
        if has_gpu:
            header += f" {'GPU(MB)':>9} {'GPU%':>6}"
        horus_logger.log.info("Resource usage report:")
        horus_logger.log.info(header)
        for r in self._records:
            row = (
                f"{str(r.get('task_name', ''))[:24]:<24} "
                f"{r.get('wall_s', 0.0):>9.2f} "
                f"{r.get('peak_rss_kb', 0.0) / 1024:>9.1f} "
                f"{r.get('cpu_pct', 0.0):>6.0f}"
            )
            if has_io:
                row += (
                    f" {r.get('fs_inputs', 0.0):>8.0f} "
                    f"{r.get('fs_outputs', 0.0):>8.0f}"
                )
            if has_gpu:
                row += (
                    f" {r.get('gpu_mem_mb_peak', 0.0):>9.1f} "
                    f"{r.get('gpu_util_pct_peak', 0.0):>6.0f}"
                )
            horus_logger.log.info(row)
