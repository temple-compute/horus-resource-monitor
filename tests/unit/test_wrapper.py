# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Unit tests for the command instrumentation wrapper and its parsers.
"""

import subprocess
from pathlib import Path

import pytest

from horus_resource_monitor.wrapper import (
    parse_gpu,
    parse_rusage,
    wrap_command,
)

# A representative GNU `/usr/bin/time -v` output block.
GNU_TIME_SAMPLE = """\
\tCommand being timed: "sh -c echo hi"
\tUser time (seconds): 0.12
\tSystem time (seconds): 0.03
\tPercent of CPU this job got: 95%
\tElapsed (wall clock) time (h:mm:ss or m:ss): 0:01.50
\tMaximum resident set size (kbytes): 204800
\tFile system inputs: 8
\tFile system outputs: 16
"""


@pytest.mark.unit
class TestParseRusage:
    """parse_rusage extracts numeric metrics from GNU time output."""

    def test_parses_all_known_fields(self) -> None:
        """
        Every recognised label is parsed into the right key/value.
        """
        m = parse_rusage(GNU_TIME_SAMPLE)
        assert m["user_s"] == 0.12
        assert m["system_s"] == 0.03
        assert m["cpu_pct"] == 95.0
        assert m["wall_s"] == 1.5  # "0:01.50" is m:ss -> 1.5 seconds
        assert m["peak_rss_kb"] == 204800.0
        assert m["fs_inputs"] == 8.0
        assert m["fs_outputs"] == 16.0

    def test_ignores_garbage(self) -> None:
        """
        Unknown or malformed lines are skipped, never raising.
        """
        assert parse_rusage("nonsense\nno colon here\n") == {}


# A representative BSD `/usr/bin/time -l` output block (macOS).
BSD_TIME_SAMPLE = """\
        0.66 real         0.40 user         0.20 sys
            55377920  maximum resident set size
                4577  page reclaims
                   3  block input operations
                   5  block output operations
"""


@pytest.mark.unit
class TestParseRusageBsd:
    """parse_rusage also understands BSD `time -l` output."""

    def test_parses_bsd_fields(self) -> None:
        """
        real/user/sys, RSS (bytes->kb) and block I/O are parsed; %CPU derived.
        """
        m = parse_rusage(BSD_TIME_SAMPLE)
        assert m["wall_s"] == 0.66
        assert m["user_s"] == 0.40
        assert m["system_s"] == 0.20
        assert m["peak_rss_kb"] == 55377920 / 1024
        assert m["fs_inputs"] == 3
        assert m["fs_outputs"] == 5
        # cpu_pct derived from (user+sys)/wall * 100.
        assert m["cpu_pct"] == pytest.approx((0.6 / 0.66) * 100)


@pytest.mark.unit
class TestParseGpu:
    """parse_gpu reduces nvidia-smi samples to peaks."""

    def test_peaks(self) -> None:
        """
        Peak memory and utilisation are taken across all samples.
        """
        csv = "0, 100, 10\n0, 300, 40\n0, 200, 25\n"
        assert parse_gpu(csv) == {
            "gpu_mem_mb_peak": 300.0,
            "gpu_util_pct_peak": 40.0,
        }

    def test_empty_is_none(self) -> None:
        """
        No usable samples -> None.
        """
        assert parse_gpu("") is None


@pytest.mark.unit
class TestWrapCommand:
    """wrap_command builds a safe, runnable instrumentation script."""

    def test_returns_unchanged_without_cwd(self) -> None:
        """
        Without a known cwd there is nowhere to put results -> no wrapping.
        """
        assert wrap_command("echo hi", None) == "echo hi"

    def test_wrapped_command_still_runs_the_inner_command(
        self, tmp_path: Path
    ) -> None:
        """
        The wrapped script always executes the user's command (whether or not
        GNU time is present) and exits with its status.
        """
        marker = tmp_path / "ran"
        script = wrap_command(f"touch {marker}", tmp_path.as_posix())
        result = subprocess.run(
            ["sh", "-c", script],
            capture_output=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0
        assert marker.exists()

    def test_wrapped_command_propagates_failure(self, tmp_path: Path) -> None:
        """
        A failing inner command surfaces its non-zero exit code.
        """
        script = wrap_command("exit 7", tmp_path.as_posix())
        result = subprocess.run(["sh", "-c", script], timeout=30, check=False)
        assert result.returncode == 7
