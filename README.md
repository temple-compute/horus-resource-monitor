# horus-resource-monitor

[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A [horus-runtime](https://github.com/temple-compute/horus-runtime) plugin that
measures each task's **RAM, CPU, wall time, disk I/O and GPU** usage, streams a
live time series while the task runs, and writes a report at the end of a run.

---

## How it works

Tasks may run on a local machine or a remote **SSH** host, reachable only
through the target channel. So instead of sampling from the orchestrator (which
would measure the wrong machine), the plugin **wraps the task's command** with
instrumentation that runs *on the host where the task runs*:

- `/usr/bin/time -v` captures peak RSS, wall/user/system time, %CPU and
  filesystem I/O into a file next to the job.
- A backgrounded `nvidia-smi` logger captures peak GPU memory / utilisation
  (best-effort; skipped when there is no NVIDIA GPU).
- A backgrounded `ps` sampler writes a **time series** of the task's process
  group, one row per second, for charting (see below).

After the task finishes, the plugin reads those files back over the same target
channel (`get_file`) — so it works identically for local and SSH targets — and
emits a `TaskResourceEvent`. A subscriber aggregates all tasks into a summary
table (logged) and a JSON report.

Three components, wired via entry points:

| Entry point | Class | Role |
|---|---|---|
| `horus.middleware.target_command` | `ResourceCommandMiddleware` | Rewrites the command to add instrumentation |
| `horus.middleware.task` | `TaskResourceMiddleware` | Reads results after the task, emits `TaskResourceEvent` |
| `horus.subscriber` | `ResourceReportSubscriber` | Renders the summary table + writes the JSON report |

The `horus.middleware.target_command` domain is provided by horus-runtime's
`TargetCommandMiddleware`, which lets a plugin transform a command for every
target type transparently — no per-task configuration.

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
epoch,rss_kb,cpu_s,gpu_mem_mb,gpu_util_pct
1785494245,82560,0.13,,
1785494246,124448,1.17,,
```

`cpu_s` is *cumulative* CPU seconds for the whole process group, not a
percentage: `ps -o pcpu` reports a lifetime average, which flattens exactly the
spikes a chart exists to show. `parse_samples()` differentiates consecutive rows
into an instantaneous `cpu_pct`.

While the task runs, `TaskResourceMiddleware` re-reads that file over the target
channel every `HORUS_RESOURCE_STREAM_INTERVAL` seconds (default 5) and emits the
new rows as a batched `TaskResourceSampleEvent`, so a consumer can chart a task
live. Sampling period is `HORUS_RESOURCE_SAMPLE_INTERVAL` (default and minimum
1 second: `date +%s` has no sub-second resolution in POSIX `sh`).

## Limitations

- Aggregate RAM/CPU/IO come from GNU `time -v` or BSD `time -l`; on a host with
  neither, the task still runs and the report shows **wall time only**.
- GPU metrics are NVIDIA-only (`nvidia-smi`).
- Only commands dispatched through `target.run_command` (e.g. the shell
  executor) are instrumented.
- The sampler writes to `$HORUS_SIDE_ARTIFACTS_DIR`, falling back to
  `<cwd>/side-artifacts`. An executor that neither exports that variable nor
  uses the task working directory as its cwd produces no time series; the
  aggregate path is unaffected.
- Sampling sums the wrapper's **process group**, so a process that detaches into
  its own group (a daemon, some batch submitters) is not counted.

---

## Development

Requires Python ≥ 3.13 and [uv](https://docs.astral.sh/uv/). During local
development the plugin builds against the in-tree horus-runtime via
`[tool.uv.sources]` in `pyproject.toml` (it depends on the
`TargetCommandMiddleware` domain).

```bash
uv sync --group dev      # create venv + install (editable horus-runtime)
uv run make test         # pytest + coverage
uv run make lint         # ruff + mypy (strict)
```

## License

MIT.
