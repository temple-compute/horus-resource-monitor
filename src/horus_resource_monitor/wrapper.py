# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Command instrumentation for horus-resource-monitor.

The task command is wrapped so that measurement happens **on the host where it
runs** (local or remote SSH), using tools already present there:

- GNU ``time -v`` (Linux, or ``gtime`` from coreutils) for RAM/CPU/wall/disk;
- else BSD ``/usr/bin/time -l`` (macOS) for the same metrics;
- else the command runs bare and only wall-time (measured by the plugin) is
  reported.

Results are written to a file in the task working directory; the plugin reads
them back over the target channel with ``get_file``.
"""

import os
import re
import shlex
from collections.abc import Iterable
from typing import Any

from horus_resource_monitor.host import host_file_command

RUSAGE_FILE = ".horus_resource.txt"
GPU_FILE = ".horus_gpu.csv"

#: Time-series sample log. Written into the task's *side-artifacts* directory
#: (not the working dir) so the runtime collects and uploads it as a side
#: product on its own, with no extra transfer step.
SAMPLES_FILE = "resource-usage.csv"

#: How much of a sample belongs to the task it is attributed to. Anything
#: measured on a process tree or a container is the task's alone; a probe that
#: can only watch a shared process (the orchestrator) says so, because a
#: consumer that cannot tell the two apart would compare them as if equal.
ATTR_EXACT = "exact"
ATTR_ESTIMATED = "estimated"

#: Column header of :data:`SAMPLES_FILE`, written once per task.
SAMPLES_HEADER = (
    "epoch,rss_kb,cpu_s,gpu_mem_mb,gpu_util_pct,"
    "io_read_b,io_write_b,attribution"
)

#: Seconds between samples. Read from the environment of the process building
#: the command (the orchestrator), not of the target host.
SAMPLE_INTERVAL_ENV = "HORUS_RESOURCE_SAMPLE_INTERVAL"
DEFAULT_SAMPLE_INTERVAL = 1.0

#: Sampling floor. Timestamps come from ``date +%s``, which has one-second
#: resolution; sampling faster than that would produce rows sharing a
#: timestamp, and the CPU delta between them would divide by zero. There is no
#: portable sub-second clock in POSIX ``sh``, so the floor is the honest limit.
MIN_SAMPLE_INTERVAL = 1.0

#: Set by the shell executor; the fallback matches ``BaseTask
#: .side_artifacts_dir`` for executors that do not export it.
SIDE_ARTIFACTS_DIR_ENV = "HORUS_SIDE_ARTIFACTS_DIR"
SIDE_ARTIFACTS_DIRNAME = "side-artifacts"

# nvidia-smi CSV columns: index, memory.used, utilization.gpu
_GPU_COLS = 3

# Samples CSV column indices.
(
    _S_EPOCH,
    _S_RSS,
    _S_CPU,
    _S_GPU_MEM,
    _S_GPU_UTIL,
    _S_IO_READ,
    _S_IO_WRITE,
    _S_ATTR,
) = range(8)

# Optional numeric columns, by sample key.
_S_OPTIONAL = {
    "gpu_mem_mb": _S_GPU_MEM,
    "gpu_util_pct": _S_GPU_UTIL,
    "io_read_b": _S_IO_READ,
    "io_write_b": _S_IO_WRITE,
}

_PCT = 100.0


def sample_interval() -> float:
    """
    Sampling period in seconds, from :data:`SAMPLE_INTERVAL_ENV`.

    Falls back to the default on anything unparseable, and never goes below
    :data:`MIN_SAMPLE_INTERVAL`, so neither a typo nor an over-eager setting
    can wedge the sampler in a busy loop.
    """
    try:
        value = float(os.environ.get(SAMPLE_INTERVAL_ENV, ""))
    except ValueError:
        return DEFAULT_SAMPLE_INTERVAL
    return max(MIN_SAMPLE_INTERVAL, value)


def _sampler_script(default_dir: str, interval: float) -> str:
    """
    Build the POSIX ``sh`` fragment that samples the task's process group.

    Every process spawned by the task inherits the wrapper shell's process
    group (a non-interactive shell has no job control), so summing ``ps`` rows
    whose pgid matches captures the task *and* its children.

    ``ps`` reports **cumulative** CPU time, not an instantaneous percentage:
    ``-o pcpu`` is a lifetime average, which would flatten exactly the spikes
    these charts exist to show. So the sample log carries raw cumulative
    seconds and :func:`parse_samples` differentiates them.
    """
    quoted_default = shlex.quote(default_dir)
    # `${VAR:-...}` with an embedded quoted default is easy to get subtly
    # wrong; a plain emptiness test is the same length and obviously correct.
    return (
        f"sd=${{{SIDE_ARTIFACTS_DIR_ENV}:-}}; "
        f'[ -n "$sd" ] || sd={quoted_default}; '
        'mkdir -p "$sd" 2>/dev/null; '
        f'samples="$sd/{SAMPLES_FILE}"; '
        '[ -f "$samples" ] || '
        f"printf '{SAMPLES_HEADER}\\n' > \"$samples\" 2>/dev/null; "
        'pg=$(ps -o pgid= -p $$ 2>/dev/null | tr -d " "); '
        "hasgpu=; command -v nvidia-smi >/dev/null 2>&1 && hasgpu=1; "
        'if [ -n "$pg" ]; then ( while :; do '
        'g=; if [ -n "$hasgpu" ]; then '
        "g=$(nvidia-smi --query-gpu=memory.used,utilization.gpu "
        "--format=csv,noheader,nounits 2>/dev/null | "
        "awk -F, '{m+=$1; if ($2>u) u=$2} "
        'END {if (NR) printf "%d,%d", m, u}\'); fi; '
        "ps -eo pgid=,rss=,time= 2>/dev/null | "
        'awk -v pg="$pg" -v ts="$(date +%s)" -v g="$g" \''
        "$1 == pg {"
        # ps prints cpu time as [dd-]hh:mm:ss; the day part is dash-separated
        # and worth handling, or any task over 24h reports nonsense.
        ' split($3, d, "-");'
        ' if (d[2] != "") { day = d[1]; hms = d[2] }'
        " else { day = 0; hms = d[1] };"
        ' n = split(hms, t, ":"); s = 0;'
        " for (i = 1; i <= n; i++) s = s * 60 + t[i];"
        " r += $2; c += s + day * 86400 }"
        ' END {if (g == "") g = ",";'
        # Trailing ",,exact": `ps` has no per-process I/O counters, and what a
        # process tree uses is the task's own — nothing else shares it.
        ' printf "%s,%d,%.2f,%s,,,'
        f"{ATTR_EXACT}"
        "\\n\", ts, r, c, g}'; "
        f"sleep {interval}; "
        'done ) >> "$samples" 2>/dev/null & samppid=$!; fi; '
    )


def wrap_command(
    cmd: str,
    cwd: str | None,
    *,
    sampler: bool = True,
    host_token: str | None = None,
) -> str:
    """
    Wrap *cmd* with resource instrumentation, writing results under *cwd*.

    Returns the original command unchanged when *cwd* is unknown (we would not
    be able to locate the result files to read them back).

    The returned string is a POSIX ``sh`` script that picks the best available
    timer at runtime and always runs the task's command, so instrumentation
    never breaks a task. Sampling and GPU metrics are best-effort: every part
    is guarded and its failure is silent.

    Set *sampler* to ``False`` when a probe on the orchestrator already samples
    this task: two writers appending to the same sample log would interleave
    their rows.

    With a *host_token*, the first thing the script does is write the host
    snapshot (see :mod:`horus_resource_monitor.host`), stamped with it.
    """
    if cwd is None:
        return cmd

    base = cwd.rstrip("/")
    rusage = shlex.quote(f"{base}/{RUSAGE_FILE}")
    gpu = shlex.quote(f"{base}/{GPU_FILE}")
    inner = shlex.quote(cmd)
    sampler_script = (
        _sampler_script(f"{base}/{SIDE_ARTIFACTS_DIRNAME}", sample_interval())
        if sampler
        else ""
    )
    # BSD `time -l` has no `-o`, so it writes its report to fd 2. We route the
    # command's own stderr to fd 4 (the real stderr) first, leaving fd 2 for
    # the report only — keeping the two streams from mixing.
    bsd_inner = shlex.quote(f"exec 2>&4; {cmd}")

    host = host_file_command(base, host_token) if host_token else ""
    return (
        host
        + "smipid=; samppid=; "
        + sampler_script
        + "if command -v nvidia-smi >/dev/null 2>&1; then "
        "nvidia-smi --query-gpu=index,memory.used,utilization.gpu "
        f"--format=csv,noheader,nounits -l 1 > {gpu} 2>/dev/null & smipid=$!; "
        "fi; "
        "if command -v gtime >/dev/null 2>&1 && "
        "gtime -v true >/dev/null 2>&1; then "
        f"gtime -v -o {rusage} sh -c {inner}; rc=$?; "
        "elif /usr/bin/time -v true >/dev/null 2>&1; then "
        f"/usr/bin/time -v -o {rusage} sh -c {inner}; rc=$?; "
        "elif /usr/bin/time -l true >/dev/null 2>&1; then "
        f"{{ /usr/bin/time -l sh -c {bsd_inner}; }} 4>&2 2>{rusage}; rc=$?; "
        f"else sh -c {inner}; rc=$?; fi; "
        '[ -n "$smipid" ] && kill "$smipid" 2>/dev/null; '
        '[ -n "$samppid" ] && kill "$samppid" 2>/dev/null; '
        "exit $rc"
    )


def _wall_to_seconds(value: str) -> float | None:
    """
    Parse GNU time's ``[h:]m:ss[.ss]`` elapsed format into seconds.
    """
    parts = value.strip().split(":")
    try:
        nums = [float(p) for p in parts]
    except ValueError:
        return None
    seconds = 0.0
    for n in nums:
        seconds = seconds * 60 + n
    return seconds


# GNU `time -v` "Label: value" fields we care about.
_GNU_LABELS = {
    "User time (seconds)": "user_s",
    "System time (seconds)": "system_s",
    "Percent of CPU this job got": "cpu_pct",
    "Maximum resident set size (kbytes)": "peak_rss_kb",
    "File system inputs": "fs_inputs",
    "File system outputs": "fs_outputs",
}

# BSD `time -l` "<value>  <label>" fields (value in bytes / counts).
_BSD_LABELS: dict[str, tuple[str, float]] = {
    # label: (metric key, multiplier)
    "maximum resident set size": ("peak_rss_kb", 1 / 1024),  # bytes -> kb
    "block input operations": ("fs_inputs", 1),
    "block output operations": ("fs_outputs", 1),
}

# BSD summary line, e.g. "  0.66 real  0.04 user  0.02 sys".
_BSD_SUMMARY = {"real": "wall_s", "user": "user_s", "sys": "system_s"}
_BSD_LINE = re.compile(r"^(\d+(?:\.\d+)?)\s+(.+)$")


def parse_rusage(text: str) -> dict[str, float]:
    """
    Parse ``time`` output (GNU ``-v`` or BSD ``-l``) into a metrics dict.

    Tolerant: only fields that are present and numeric are included; unknown or
    malformed lines are ignored (never raises).
    """
    metrics: dict[str, float] = {}
    for raw in text.splitlines():
        stripped = raw.strip()

        # GNU: "Label: value" (labels/values may contain plain colons).
        label, sep, value = stripped.partition(": ")
        if sep:
            _parse_gnu(label.strip(), value.strip().rstrip("%"), metrics)
            continue

        # BSD summary line: "<n> real <n> user <n> sys".
        if " real" in stripped and " user" in stripped:
            _parse_bsd_summary(stripped.split(), metrics)
            continue

        # BSD "<value>  <label words>".
        m = _BSD_LINE.match(stripped)
        if m and m.group(2) in _BSD_LABELS:
            key, mult = _BSD_LABELS[m.group(2)]
            metrics[key] = float(m.group(1)) * mult

    _fill_cpu_pct(metrics)
    return metrics


def _parse_gnu(label: str, value: str, metrics: dict[str, float]) -> None:
    """Record one GNU ``time -v`` field."""
    if label == "Elapsed (wall clock) time (h:mm:ss or m:ss)":
        wall = _wall_to_seconds(value)
        if wall is not None:
            metrics["wall_s"] = wall
        return
    key = _GNU_LABELS.get(label)
    if key is None:
        return
    try:
        metrics[key] = float(value)
    except ValueError:
        pass


def _parse_bsd_summary(tokens: list[str], metrics: dict[str, float]) -> None:
    """Record the BSD ``time -l`` real/user/sys summary line."""
    for i in range(0, len(tokens) - 1, 2):
        key = _BSD_SUMMARY.get(tokens[i + 1])
        if key is None:
            continue
        try:
            metrics[key] = float(tokens[i])
        except ValueError:
            continue


def _fill_cpu_pct(metrics: dict[str, float]) -> None:
    """Derive %CPU from user+sys over wall when the timer didn't report it."""
    wall = metrics.get("wall_s", 0.0)
    if "cpu_pct" not in metrics and wall > 0:
        cpu = metrics.get("user_s", 0.0) + metrics.get("system_s", 0.0)
        metrics["cpu_pct"] = cpu / wall * 100


def parse_samples(text: str) -> list[dict[str, Any]]:
    """
    Parse a :data:`SAMPLES_FILE` log into a time series.

    Each row gains a ``cpu_pct`` derived from the change in cumulative CPU
    seconds over the change in wall time, which is what makes the chart show
    real spikes rather than a lifetime average. The first row has no
    predecessor, so its ``cpu_pct`` is 0.

    Tolerant in the same spirit as :func:`parse_rusage`: the header, partial
    trailing lines (the file is read while it is being written) and malformed
    rows are skipped, and it never raises.
    """
    rows: list[dict[str, Any]] = []
    prev: tuple[float, float] | None = None

    for line in text.splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) <= _S_CPU:
            continue
        try:
            epoch = float(cols[_S_EPOCH])
            rss_kb = float(cols[_S_RSS])
            cpu_s = float(cols[_S_CPU])
        except ValueError:
            continue  # header row, or a line torn mid-write

        row: dict[str, Any] = {
            "t": epoch,
            "rss_kb": rss_kb,
            "cpu_s": cpu_s,
            "cpu_pct": 0.0,
            # Rows written before the column existed are process-tree rows,
            # which were always exact.
            "attribution": _attribution(cols),
        }
        if prev is not None and epoch > prev[0]:
            row["cpu_pct"] = max(
                0.0, (cpu_s - prev[1]) / (epoch - prev[0]) * _PCT
            )
        _add_optional_columns(cols, row)

        prev = (epoch, cpu_s)
        rows.append(row)

    return rows


def _attribution(cols: list[str]) -> str:
    """Read a row's attribution, defaulting to exact."""
    if len(cols) > _S_ATTR and cols[_S_ATTR] == ATTR_ESTIMATED:
        return ATTR_ESTIMATED
    return ATTR_EXACT


def _add_optional_columns(cols: list[str], row: dict[str, Any]) -> None:
    """Record the optional GPU / I/O columns of a sample row, when present."""
    for key, index in _S_OPTIONAL.items():
        if len(cols) <= index or not cols[index]:
            continue
        try:
            row[key] = float(cols[index])
        except ValueError:
            pass


def format_samples(rows: Iterable[dict[str, Any]]) -> str:
    """
    Render sampled rows as a :data:`SAMPLES_FILE` log.

    The inverse of :func:`parse_samples`, for probes that sample from the
    orchestrator instead of from an on-host shell: the CSV stays the single
    format both halves speak, so what a consumer reads is the same whichever
    probe produced it.
    """
    lines = [SAMPLES_HEADER]
    for row in rows:
        cells = [
            f"{float(row.get('t', 0.0)):.3f}",
            f"{float(row.get('rss_kb', 0.0)):.0f}",
            f"{float(row.get('cpu_s', 0.0)):.2f}",
        ]
        cells += [
            "" if key not in row else f"{float(row[key]):.0f}"
            for key in _S_OPTIONAL
        ]
        cells.append(str(row.get("attribution", ATTR_EXACT)))
        lines.append(",".join(cells))
    return "\n".join(lines) + "\n"


def parse_gpu(csv: str) -> dict[str, float] | None:
    """
    Reduce an ``nvidia-smi`` CSV sample log to peak memory / utilisation.

    Returns ``None`` when there are no usable samples.
    """
    mem_peak = 0.0
    util_peak = 0.0
    seen = False
    for line in csv.splitlines():
        cols = [c.strip() for c in line.split(",")]
        if len(cols) < _GPU_COLS:
            continue
        try:
            mem = float(cols[1])
            util = float(cols[2])
        except ValueError:
            continue
        seen = True
        mem_peak = max(mem_peak, mem)
        util_peak = max(util_peak, util)
    if not seen:
        return None
    return {"gpu_mem_mb_peak": mem_peak, "gpu_util_pct_peak": util_peak}
