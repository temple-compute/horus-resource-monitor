# horus-resource-monitor

[![Python 3.13+](https://img.shields.io/badge/python-3.13%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A [horus-runtime](https://github.com/temple-compute/horus-runtime) plugin that
measures each task's **RAM, CPU, wall time, disk I/O and GPU** usage and writes
a report at the end of a run.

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

## Limitations

- RAM/CPU/IO need GNU coreutils `time` on the host (Linux). On hosts whose
  `/usr/bin/time` lacks `-v` (e.g. macOS/BSD) the task still runs and the report
  shows **wall time only**.
- GPU metrics are NVIDIA-only (`nvidia-smi`).
- Only commands dispatched through `target.run_command` (e.g. the shell
  executor) are instrumented.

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
