# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
What machine a task runs on, and how much of it the task was given.

One POSIX ``sh`` snapshot, taken where the task runs: injected into the
wrapped command for a remote target (so on a Slurm cluster it describes the
compute node inside the job's allocation, not the login node), and run
directly for work on the orchestrator's own machine. Either way the same
``key=value`` text comes out and :func:`parse_host_info` reads it.

"Allocated" is what the task can actually use, which is narrower than the
host whenever something constrains it:

- CPUs: ``nproc`` honours the affinity mask (Slurm, ``taskset``, a Docker
  cpuset), and a cgroup ``cpu.max`` quota caps it further;
- memory: the tightest ``memory.max`` on the cgroup path, because Slurm sets
  the limit on the job's cgroup, not on the step's leaf;
- GPUs: ``nvidia-smi`` lists every GPU it can see, ``CUDA_VISIBLE_DEVICES``
  says which ones are the task's.
"""

import asyncio
import shlex
from typing import Any

HOST_FILE = ".horus_host.txt"

#: Generous: the only slow part is ``nvidia-smi`` starting up.
LOCAL_SNAPSHOT_TIMEOUT = 15.0

#: Environment variables worth keeping from a Slurm job, by output key.
_SLURM_VARS = {
    "SLURM_JOB_ID": "job_id",
    "SLURM_JOB_PARTITION": "partition",
    "SLURM_JOB_NODELIST": "nodelist",
    "SLURM_CPUS_PER_TASK": "cpus_per_task",
    "SLURM_MEM_PER_NODE": "mem_per_node_mb",
    "SLURM_MEM_PER_CPU": "mem_per_cpu_mb",
    "SLURM_JOB_GPUS": "job_gpus",
}
_SLURM_INTS = {"cpus_per_task", "mem_per_node_mb", "mem_per_cpu_mb"}

# nvidia-smi columns: index, name, memory.total, uuid, driver_version
_GPU_COLS = 5

_KB = 1024
_MB = 1024 * 1024
_CGROUP_ROOT = "/sys/fs/cgroup"


def host_script(directory: str) -> str:
    """
    Build the ``sh`` fragment that prints the snapshot, one ``key=value`` per
    line. *directory* is where free disk space is measured.

    Every probe is guarded and silent: a missing tool leaves its key empty,
    and the parser drops empty keys.
    """
    quoted = shlex.quote(directory)
    slurm = " ".join(_SLURM_VARS)
    return (
        "printf 'hostname=%s\\n' \"$(uname -n 2>/dev/null)\"; "
        "printf 'os=%s\\n' \"$(uname -sr 2>/dev/null)\"; "
        "printf 'arch=%s\\n' \"$(uname -m 2>/dev/null)\"; "
        "m=$(sed -n 's/^model name[[:space:]]*:[[:space:]]*//p' "
        "/proc/cpuinfo 2>/dev/null | head -n 1); "
        '[ -n "$m" ] || m=$(lscpu 2>/dev/null | '
        "sed -n 's/^Model name:[[:space:]]*//p' | head -n 1); "
        '[ -n "$m" ] || m=$(sysctl -n machdep.cpu.brand_string 2>/dev/null); '
        "printf 'cpu_model=%s\\n' \"$m\"; "
        "printf 'cpus_host=%s\\n' "
        '"$(getconf _NPROCESSORS_ONLN 2>/dev/null)"; '
        "printf 'cpus_affinity=%s\\n' \"$(nproc 2>/dev/null)\"; "
        "printf 'mem_total_kb=%s\\n' \"$(sed -n "
        "'s/^MemTotal:[[:space:]]*\\([0-9]*\\).*/\\1/p' /proc/meminfo "
        '2>/dev/null)"; '
        "printf 'mem_total_b=%s\\n' \"$(sysctl -n hw.memsize 2>/dev/null)\"; "
        # cgroup v2: walk from this process's cgroup up to the root.
        "if [ -r /proc/self/cgroup ]; then "
        f"d={_CGROUP_ROOT}$(sed -n 's/^0:://p' /proc/self/cgroup); "
        "d=${d%/}; while :; do "
        '[ -r "$d/memory.max" ] && '
        'printf \'cg_mem_max=%s\\n\' "$(cat "$d/memory.max")"; '
        '[ -r "$d/cpu.max" ] && '
        'printf \'cg_cpu_max=%s\\n\' "$(cat "$d/cpu.max")"; '
        f'case "$d" in {_CGROUP_ROOT}/*) d=${{d%/*}} ;; *) break ;; esac; '
        "done; fi; "
        # shortcut: cgroup v1 is read at the hierarchy root only, which is
        # where a container sees its own limits; nested v1 hierarchies on a
        # bare host are not walked. Upgrade if a v1 batch cluster needs it.
        f"v1={_CGROUP_ROOT}/memory/memory.limit_in_bytes; "
        '[ -r "$v1" ] && printf \'cg_mem_max=%s\\n\' "$(cat "$v1")"; '
        f"q=$(cat {_CGROUP_ROOT}/cpu/cpu.cfs_quota_us 2>/dev/null); "
        f"p=$(cat {_CGROUP_ROOT}/cpu/cpu.cfs_period_us 2>/dev/null); "
        '[ -n "$q" ] && [ "$q" != -1 ] && '
        'printf \'cg_cpu_max=%s %s\\n\' "$q" "$p"; '
        f"df -Pk {quoted} 2>/dev/null | "
        "awk 'NR == 2 {print \"disk_free_kb=\" $4}'; "
        "if command -v nvidia-smi >/dev/null 2>&1; then "
        "nvidia-smi --query-gpu=index,name,memory.total,uuid,driver_version "
        "--format=csv,noheader,nounits 2>/dev/null | sed 's/^/gpu=/'; fi; "
        # Set-but-empty means "no GPUs", which is not the same as unset.
        '[ -n "${CUDA_VISIBLE_DEVICES+x}" ] && '
        "printf 'cuda_visible_devices=%s\\n' \"$CUDA_VISIBLE_DEVICES\"; "
        f"for v in {slurm}; do "
        'eval "x=\\${$v-}"; '
        '[ -n "$x" ] && printf \'%s=%s\\n\' "$v" "$x"; done; '
        # A skipped last probe must not read as a failed snapshot.
        ": ; "
    )


def host_file_command(directory: str, token: str) -> str:
    """
    The fragment the command wrapper runs first: write the snapshot to
    :data:`HOST_FILE` in *directory*, stamped with *token*.

    Written to a temporary name and moved into place, so a reader polling for
    the file never sees half of it. The token tells this attempt's snapshot
    from one an earlier attempt left in the same directory.
    """
    path = shlex.quote(f"{directory.rstrip('/')}/{HOST_FILE}")
    tmp = shlex.quote(f"{directory.rstrip('/')}/{HOST_FILE}.tmp")
    return (
        f"{{ printf 'token=%s\\n' {shlex.quote(token)}; "
        f"{host_script(directory)}}} > {tmp} 2>/dev/null && "
        f"mv -f {tmp} {path} 2>/dev/null; "
    )


async def local_host_info(directory: str) -> dict[str, Any] | None:
    """
    Take the snapshot on this machine, for work that runs here.

    ``None`` when ``sh`` is missing or the snapshot does not finish in time.
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            "sh",
            "-c",
            host_script(directory),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        out, _ = await asyncio.wait_for(
            proc.communicate(), LOCAL_SNAPSHOT_TIMEOUT
        )
    except (OSError, TimeoutError):
        return None
    return parse_host_info(out.decode("utf-8", "replace"))


def parse_host_info(
    text: str, token: str | None = None
) -> dict[str, Any] | None:
    """
    Read a snapshot into the dict carried by ``TaskHostEvent``.

    Returns ``None`` when there is nothing usable, or when *token* is given
    and the snapshot was written for another attempt. Tolerant like the
    other parsers here: unknown keys and malformed values are skipped.
    """
    fields: dict[str, list[str]] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        # Empty values are kept: an empty CUDA_VISIBLE_DEVICES means "no
        # GPUs". Every reader below skips empties for its own key.
        if sep:
            fields.setdefault(key.strip(), []).append(value.strip())

    if token is not None and _first(fields, "token") != token:
        return None

    info: dict[str, Any] = {}
    for key in ("hostname", "os", "arch", "cpu_model"):
        if found := _first(fields, key):
            info[key] = found

    _add_cpus(fields, info)
    _add_memory(fields, info)
    if (disk := _number(_first(fields, "disk_free_kb"))) is not None:
        info["disk_free_mb"] = round(disk / _KB)
    _add_gpus(fields, info)
    _add_slurm(fields, info)
    return info or None


def _first(fields: dict[str, list[str]], key: str) -> str | None:
    """The first value recorded for *key*."""
    values = fields.get(key)
    return values[0] if values else None


def _number(value: str | None) -> float | None:
    """A float, or ``None`` for anything that is not one."""
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _add_cpus(fields: dict[str, list[str]], info: dict[str, Any]) -> None:
    """Host CPU count, and what the affinity mask and quota leave of it."""
    host = _number(_first(fields, "cpus_host"))
    if host is not None:
        info["cpus_host"] = int(host)
    allocated = _number(_first(fields, "cpus_affinity")) or host
    for raw in fields.get("cg_cpu_max", []):
        quota, _, period = raw.partition(" ")
        q, p = _number(quota), _number(period)  # "max" -> None: no quota
        if q is not None and p:
            cores = q / p
            allocated = cores if allocated is None else min(allocated, cores)
    if allocated is not None:
        info["cpus_allocated"] = (
            int(allocated) if allocated == int(allocated) else allocated
        )


def _add_memory(fields: dict[str, list[str]], info: dict[str, Any]) -> None:
    """Host RAM, and the tightest cgroup limit below it, in MB."""
    total_kb = _number(_first(fields, "mem_total_kb"))
    total_b = _number(_first(fields, "mem_total_b"))
    total = total_kb * _KB if total_kb else total_b
    if total:
        info["mem_total_mb"] = round(total / _MB)
    limits = [n for raw in fields.get("cg_mem_max", []) if (n := _number(raw))]
    # "max" parses to nothing; cgroup v1 spells "unlimited" as a number
    # far above the host's RAM, so only a limit below the total counts.
    if limits and (not total or min(limits) < total):
        info["mem_limit_mb"] = round(min(limits) / _MB)


def _add_gpus(fields: dict[str, list[str]], info: dict[str, Any]) -> None:
    """The GPUs the task may use, and the driver version."""
    gpus: list[dict[str, Any]] = []
    driver = None
    for raw in fields.get("gpu", []):
        cols = [c.strip() for c in raw.split(",")]
        if len(cols) < _GPU_COLS:
            continue
        index, memory = _number(cols[0]), _number(cols[2])
        if index is None:
            continue
        gpu: dict[str, Any] = {"index": int(index), "name": cols[1]}
        if memory is not None:
            gpu["memory_mb"] = round(memory)
        gpu["uuid"] = cols[3]
        driver = driver or cols[4]
        gpus.append(gpu)

    visible = _first(fields, "cuda_visible_devices")
    if visible is not None:
        gpus = _visible_gpus(gpus, visible)
    if gpus:
        info["gpus"] = gpus
        if driver:
            info["gpu_driver"] = driver


def _visible_gpus(
    gpus: list[dict[str, Any]], visible: str
) -> list[dict[str, Any]]:
    """
    Keep the GPUs ``CUDA_VISIBLE_DEVICES`` names, by index or UUID prefix.

    When none of its entries match what ``nvidia-smi`` lists (device
    cgroups can renumber what a job sees), the list is kept as is: showing
    the GPUs the job can see beats showing none.
    """
    entries = [e.strip() for e in visible.split(",") if e.strip()]
    if not entries:
        return []
    kept = [
        g
        for g in gpus
        if any(
            e == str(g["index"]) or str(g.get("uuid", "")).startswith(e)
            for e in entries
        )
    ]
    return kept or gpus


def _add_slurm(fields: dict[str, list[str]], info: dict[str, Any]) -> None:
    """The Slurm job the task runs in, when it runs in one."""
    slurm: dict[str, Any] = {}
    for var, key in _SLURM_VARS.items():
        value = _first(fields, var)
        if value is None:
            continue
        if key in _SLURM_INTS:
            number = _number(value)
            if number is not None:
                slurm[key] = int(number)
        else:
            slurm[key] = value
    if slurm:
        info["slurm"] = slurm


def summarise_host(info: dict[str, Any]) -> str:
    """
    One line for logs: GPUs, CPUs and memory, in that order.
    """
    parts: list[str] = []
    names: dict[str, int] = {}
    for gpu in info.get("gpus", []):
        names[gpu["name"]] = names.get(gpu["name"], 0) + 1
    parts += [f"{n} x {name}" for name, n in names.items()]

    alloc, host = info.get("cpus_allocated"), info.get("cpus_host")
    if alloc is not None and host is not None and alloc != host:
        parts.append(f"{alloc:g} of {host} CPUs")
    elif host is not None:
        parts.append(f"{host} CPUs")

    limit, total = info.get("mem_limit_mb"), info.get("mem_total_mb")
    if limit is not None and total is not None:
        parts.append(f"{_size(limit)} of {_size(total)} RAM")
    elif total is not None:
        parts.append(f"{_size(total)} RAM")
    return ", ".join(parts)


def _size(mb: float) -> str:
    """Megabytes as MB below a gigabyte, GB from there."""
    return f"{mb:.0f} MB" if mb < _KB else f"{mb / _KB:.3g} GB"
