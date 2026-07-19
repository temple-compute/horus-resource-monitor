# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Unit tests for the ResourceReportSubscriber: it aggregates task metrics into a
summary table and a JSON report at workflow end.
"""

import json
from pathlib import Path

import pytest
from horus_builtin.event.workflow_event import HorusWorkflowEvent

from horus_resource_monitor.event.report_subscriber import (
    ResourceReportSubscriber,
)
from horus_resource_monitor.event.resource_event import TaskResourceEvent


def _sub(report_path: Path) -> ResourceReportSubscriber:
    """Build a subscriber writing to *report_path* (no atexit)."""
    sub = ResourceReportSubscriber()
    # Point the report at the temp path without registering atexit.
    sub._report_path = lambda: str(report_path)  # type: ignore[method-assign]
    return sub


@pytest.mark.unit
class TestResourceReportSubscriber:
    """Collect events, then render + write on workflow end."""

    def test_writes_json_report_on_workflow_end(self, tmp_path: Path) -> None:
        """
        Collected task events are written to the JSON report when the workflow
        completes, one record per task.
        """
        path = tmp_path / "report.json"
        sub = _sub(path)
        sub.handle(
            TaskResourceEvent(
                task_id="t1",
                task_name="build",
                data={
                    "wall_s": 2.5,
                    "peak_rss_kb": 204800,
                    "cpu_pct": 88,
                    "fs_inputs": 8,
                    "fs_outputs": 16,
                },
            )
        )
        sub.handle(
            TaskResourceEvent(
                task_id="t2",
                task_name="train",
                data={"wall_s": 41.0, "gpu_mem_mb_peak": 2048},
            )
        )
        sub.handle(HorusWorkflowEvent(workflow_name="wf"))

        records = json.loads(path.read_text())
        assert [r["task_name"] for r in records] == ["build", "train"]
        assert records[0]["peak_rss_kb"] == 204800
        assert records[1]["gpu_mem_mb_peak"] == 2048

    def test_report_written_only_once(self, tmp_path: Path) -> None:
        """
        A second workflow-end event does not overwrite / duplicate the report.
        """
        path = tmp_path / "report.json"
        sub = _sub(path)
        sub.handle(TaskResourceEvent(task_name="a", data={"wall_s": 1.0}))
        sub.handle(HorusWorkflowEvent(workflow_name="wf"))
        mtime = path.stat().st_mtime_ns

        sub.handle(HorusWorkflowEvent(workflow_name="wf"))
        assert path.stat().st_mtime_ns == mtime

    def test_no_records_writes_nothing(self, tmp_path: Path) -> None:
        """
        With no task events, no report file is produced.
        """
        path = tmp_path / "report.json"
        sub = _sub(path)
        sub.handle(HorusWorkflowEvent(workflow_name="wf"))
        assert not path.exists()
