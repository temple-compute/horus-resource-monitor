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

import re
import shlex

RUSAGE_FILE = ".horus_resource.txt"
GPU_FILE = ".horus_gpu.csv"

# nvidia-smi CSV columns: index, memory.used, utilization.gpu
_GPU_COLS = 3


def wrap_command(cmd: str, cwd: str | None) -> str:
    """
    Wrap *cmd* with resource instrumentation, writing results under *cwd*.

    Returns the original command unchanged when *cwd* is unknown (we would not
    be able to locate the result files to read them back).

    The returned string is a POSIX ``sh`` script that picks the best available
    timer at runtime and always runs the task's command, so instrumentation
    never breaks a task. GPU sampling is best-effort via ``nvidia-smi``.
    """
    if cwd is None:
        return cmd

    rusage = shlex.quote(f"{cwd.rstrip('/')}/{RUSAGE_FILE}")
    gpu = shlex.quote(f"{cwd.rstrip('/')}/{GPU_FILE}")
    inner = shlex.quote(cmd)
    # BSD `time -l` has no `-o`, so it writes its report to fd 2. We route the
    # command's own stderr to fd 4 (the real stderr) first, leaving fd 2 for
    # the report only — keeping the two streams from mixing.
    bsd_inner = shlex.quote(f"exec 2>&4; {cmd}")

    return (
        "smipid=; "
        "if command -v nvidia-smi >/dev/null 2>&1; then "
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
