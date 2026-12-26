# horus-resource-monitor

[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/license/mit)

A [horus-runtime](https://github.com/temple-compute/horus-runtime) plugin that
measures each task's **RAM, CPU, wall time, disk I/O and GPU** usage, streams a
live time series while the task runs, and writes a report at the end of a run.

## Install

```bash
pip install horus-resource-monitor
```

Horus loads the plugin on its own: every `horus run` in that environment is
measured from then on, and writes `horus_resource_report.json` in the current
directory. Everything stays on your machines; nothing is sent anywhere.

---

## How it works

Every task is watched by a **probe**, chosen from the `ResourceScope` its
executor declares. An executor written after
this plugin is measured correctly as long as it answers the scope question:

| Scope | Probe | How |
|---|---|---|
| `process_tree`, orchestrator-local | `ProcessTreeProbe` | `psutil`, walking the tree from the spawned pid |
| `process_tree`, anywhere else | `ShellSamplerProbe` | a `ps` sampler injected into the command, read back over the channel |
| `container` | `ContainerProbe` | `docker stats`, run through the target |
| `in_process` | `InProcessProbe` | `psutil` on the orchestrator, as a delta over a baseline |

Probes live under the `horus.resource_probe` entry point, so a plugin can
contribute one for a scope this plugin has never heard of.

Aggregate metrics still come from instrumentation on the host where the task
runs, so they are right for a remote target too:

- `/usr/bin/time -v` captures peak RSS, wall/user/system time, %CPU and
  filesystem I/O into a file next to the job.
- A backgrounded `nvidia-smi` logger captures peak GPU memory / utilisation
  (best-effort; skipped when there is no NVIDIA GPU).
- A backgrounded `ps` sampler writes a **time series** of the task's process
  group, one row per second — only when no local probe is watching the task.

After the task finishes, the plugin reads those files back over the same target
channel (`get_file`) — so it works identically for local and SSH targets — and
emits a `TaskResourceEvent`. A subscriber aggregates all tasks into a summary
table (logged) and a JSON report.

Four components, wired via entry points:

| Entry point | Class | Role |
|---|---|---|
| `horus.middleware.executor` | `ResourceProbeMiddleware` | Runs a probe around **every** executor; writes the time series |
| `horus.middleware.target_command` | `ResourceCommandMiddleware` | Rewrites the command to add instrumentation; hands the spawned pid to the probe |
| `horus.middleware.task` | `TaskResourceMiddleware` | Reads aggregate results after the task, emits `TaskResourceEvent` |
| `horus.subscriber` | `ResourceReportSubscriber` | Renders the summary table + writes the JSON report |

`ResourceProbeMiddleware` finishes before `BaseExecutor.execute` collects side
artifacts, so the CSV it writes is picked up and uploaded by the existing
side-product path with no extra transfer.

## Report

At workflow end (and via an `atexit` backstop for single-task runs), a table is
logged and a JSON report is written:

```
TASK                       WALL(s)   RAM(MB)   CPU%     IO_R     IO_W
train                        41.00    2148.0    310      128     4096
```

Set `HORUS_RESOURCE_REPORT` to choose the JSON path (default
`./horus_resource_report.json`).

## Time series

Alongside the aggregate report, the sampler writes `resource-usage.csv` into the
task's **side-artifacts directory**, so the runtime collects and uploads it as a
side product with no extra transfer step:

```
epoch,rss_kb,cpu_s,gpu_mem_mb,gpu_util_pct,io_read_b,io_write_b,attribution
1785494245.112,82560,0.13,,,0,4096,exact
1785494245.213,124448,1.17,,,0,8192,exact
```

`attribution` is `exact` when the samples are the task's alone, and `estimated`
when they are not — an in-process task shares the orchestrator with everything
else in flight, and says so rather than pretending.

`cpu_s` is *cumulative* CPU seconds for the whole process group, not a
percentage: `ps -o pcpu` reports a lifetime average, which flattens exactly the
spikes a chart exists to show. `parse_samples()` differentiates consecutive rows
into an instantaneous `cpu_pct`.

While the task runs, `ResourceProbeMiddleware` drains the probe every
`HORUS_RESOURCE_STREAM_INTERVAL` seconds (default 5) and emits the new rows as a
batched `TaskResourceSampleEvent`, so a consumer can chart a task live.

`psutil`-based probes sample every 0.1 s for the first few seconds and every
second afterwards, so a task shorter than the sampling period is still measured
instead of producing an empty series. The shell sampler keeps its one-second
floor (`HORUS_RESOURCE_SAMPLE_INTERVAL`): `date +%s` has no sub-second
resolution in POSIX `sh`.

## Machine

Once per task attempt, as soon as the task has a machine, a `TaskHostEvent`
(`task_host_event`) reports what that machine is and how much of it the task
was given: host name, OS, CPU model, CPUs on the host and allocated (affinity
mask and cgroup quota), RAM and the tightest cgroup memory limit, free disk in
the working directory, the NVIDIA GPUs named by `CUDA_VISIBLE_DEVICES`, and
the Slurm job when there is one.

- On the orchestrator's own machine (and for in-process work) the snapshot is
  taken before the task starts.
- On a remote target the wrapped command takes it on the host as its first
  step, into `.horus_host.txt` in the working directory, and it is reported on
  the next poll (`HORUS_RESOURCE_STREAM_INTERVAL`). On Slurm that is when the
  job leaves the queue and starts on its compute node.

## Limitations

- Aggregate RAM/CPU/IO come from GNU `time -v` or BSD `time -l`; on a host with
  neither, the task still runs and the report shows **wall time only**.
- GPU metrics and the machine's GPU list are NVIDIA-only (`nvidia-smi`).
- The machine snapshot on a remote target comes from the wrapped command, so an
  executor that does not dispatch through `target.run_command` reports no
  machine. cgroup v1 limits are read at the hierarchy root only (where a
  container sees its own).
- Aggregate metrics (the report table) still come from `time`, so they cover
  only executors that dispatch through `target.run_command`. The **time series**
  covers every executor.
- `ContainerProbe` reports memory and %CPU only, and needs a `docker`-compatible
  CLI on the target.
- The shell sampler writes to `$HORUS_SIDE_ARTIFACTS_DIR`, falling back to
  `<cwd>/side-artifacts`. An executor that neither exports that variable nor
  uses the task working directory as its cwd produces no time series; the
  aggregate path is unaffected.
- The shell sampler sums the wrapper's **process group**, so a process that
  detaches into its own group (a daemon, some batch submitters) is not counted.
  `ProcessTreeProbe` walks parent/child links instead and is unaffected.

---

## Development

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --group dev      # create venv + install
uv run make test         # pytest + coverage
uv run make lint         # ruff + mypy (strict)
```

### Releasing

Releases use calendar versions: the first
release of a day is tagged `vYYYY.M.D` (today in UTC, no zero padding), and
later ones that day `vYYYY.M.D.1`, `.2` and so on (`v2026.12.4`, then
`v2026.12.4.1`). The package version is the tag without the `v`, so
`2026.12.4`. Older `v0.x` releases stay as they are, and calendar
versions sort above them.

Merging to `main` never releases. To cut one by hand:

```bash
make release ARGS=--dry-run   # print the next tag only
make release                  # signed tag on origin/main, push, GitHub release
```

Publishing the GitHub release runs the Release workflow, which rejects any
tag that is not `vYYYY.M.D` or `vYYYY.M.D.N` and uploads the package to PyPI.

## License

MIT.
