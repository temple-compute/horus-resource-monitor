# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Unit tests for the command instrumentation wrapper and its parsers.
"""

import subprocess
from pathlib import Path

import pytest

from horus_resource_monitor.wrapper import (
    DEFAULT_SAMPLE_INTERVAL,
    MIN_SAMPLE_INTERVAL,
    SAMPLES_FILE,
    SIDE_ARTIFACTS_DIR_ENV,
    SIDE_ARTIFACTS_DIRNAME,
    parse_gpu,
    parse_rusage,
    parse_samples,
    sample_interval,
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


# One sample per second: epoch, RSS, cumulative CPU seconds, no GPU columns.
SAMPLES_LOG = """\
epoch,rss_kb,cpu_s,gpu_mem_mb,gpu_util_pct
1000,2048,0.50,,
1001,4096,1.50,,
1002,8192,3.00,,
"""


@pytest.mark.unit
class TestParseSamples:
    """parse_samples turns the sample log into a chartable series."""

    def test_differentiates_cpu_seconds(self) -> None:
        """
        cpu_pct is the change in cumulative CPU seconds over wall time; the
        first row has no predecessor so it is 0.
        """
        rows = parse_samples(SAMPLES_LOG)
        assert [r["rss_kb"] for r in rows] == [2048, 4096, 8192]
        assert [r["cpu_pct"] for r in rows] == [0.0, 100.0, 150.0]
        assert "gpu_mem_mb" not in rows[0]

    def test_reads_gpu_columns(self) -> None:
        """
        GPU columns are picked up when the host reported them.
        """
        rows = parse_samples("1000,10,0.0,512,80\n")
        assert rows[0]["gpu_mem_mb"] == 512.0
        assert rows[0]["gpu_util_pct"] == 80.0

    def test_skips_header_and_torn_lines(self) -> None:
        """
        The header, short rows and a line caught mid-write are all skipped
        rather than raising: the log is read while it is being appended to.
        """
        torn = SAMPLES_LOG + "1003,9999"
        assert len(parse_samples(torn)) == 3
        assert parse_samples("garbage\n\n,,\n") == []

    def test_non_monotonic_clock_does_not_go_negative(self) -> None:
        """
        A clock that steps backwards must not produce a negative percentage.
        """
        rows = parse_samples("1000,10,5.0,,\n999,10,1.0,,\n")
        assert rows[1]["cpu_pct"] == 0.0


@pytest.mark.unit
class TestSampleInterval:
    """The sampling period is env-configurable but always sane."""

    @pytest.mark.parametrize("value", ["", "abc"])
    def test_bad_values_fall_back(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        """
        Unparseable intervals fall back to the default.
        """
        monkeypatch.setenv("HORUS_RESOURCE_SAMPLE_INTERVAL", value)
        assert sample_interval() == DEFAULT_SAMPLE_INTERVAL

    @pytest.mark.parametrize("value", ["0", "-1", "0.25"])
    def test_clamped_to_the_clock_resolution(
        self, monkeypatch: pytest.MonkeyPatch, value: str
    ) -> None:
        """
        Sub-second sampling is refused: `date +%s` has one-second resolution,
        so faster rows would share a timestamp and their CPU delta would
        divide by zero.
        """
        monkeypatch.setenv("HORUS_RESOURCE_SAMPLE_INTERVAL", value)
        assert sample_interval() == MIN_SAMPLE_INTERVAL

    def test_reads_env(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A valid interval above the floor is used as given."""
        monkeypatch.setenv("HORUS_RESOURCE_SAMPLE_INTERVAL", "2.5")
        assert sample_interval() == 2.5


@pytest.mark.unit
class TestSampler:
    """The wrapped command leaves a usable sample log behind."""

    def _run(self, script: str) -> None:
        subprocess.run(["sh", "-c", script], timeout=60, check=True)

    def test_writes_samples_to_side_artifacts_dir(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        With no HORUS_SIDE_ARTIFACTS_DIR exported, the sampler falls back to
        the side-artifacts directory under the task working dir, which is
        where the runtime collects side products from.
        """
        monkeypatch.delenv(SIDE_ARTIFACTS_DIR_ENV, raising=False)
        self._run(wrap_command("sleep 2.5", tmp_path.as_posix()))

        log = tmp_path / SIDE_ARTIFACTS_DIRNAME / SAMPLES_FILE
        rows = parse_samples(log.read_text())
        assert rows, "sampler produced no rows"
        assert all(r["rss_kb"] > 0 for r in rows)

    def test_honours_side_artifacts_dir_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """
        When the executor exports the side-artifacts directory, that wins.
        """
        target = tmp_path / "elsewhere"
        monkeypatch.setenv(SIDE_ARTIFACTS_DIR_ENV, str(target))
        self._run(wrap_command("sleep 2.5", tmp_path.as_posix()))

        assert parse_samples((target / SAMPLES_FILE).read_text())
