# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Command-injection half of the resource monitor.

Registered under the ``horus.middleware.target_command`` entry point. Two jobs,
both of which need the command itself and so cannot live in the executor
middleware:

- wrap the command with on-host ``time``/``nvidia-smi`` instrumentation, plus
  the shell sampler when the probe watching this task is the one that reads
  its log back (a remote target the orchestrator cannot see into);
- hand the pid of the spawned process to that probe. The process is created
  inside ``_execute``, where the executor middleware never sees it, so it is
  caught here on the way out and correlated through the runtime's
  ``running_task`` context.

It does **not** read the results here: a detached ``run_command`` returns
before the job finishes, so the result files are read later by
:mod:`.task_resources` once the task has completed.
"""

from collections.abc import Awaitable, Callable

from horus_runtime.core.target.channel import ChannelProcess
from horus_runtime.middleware.target_command import (
    TargetCommandMiddleware,
    TargetCommandMiddlewareContext,
)

from horus_resource_monitor.middleware.executor_probe import (
    active_probe,
    attach_pid,
)
from horus_resource_monitor.wrapper import wrap_command


class ResourceCommandMiddleware(TargetCommandMiddleware):
    """
    Wrap the outgoing command with resource instrumentation, and report back
    the pid it runs under.
    """

    async def wrap[R](
        self,
        context: TargetCommandMiddlewareContext,
        call_next: Callable[[], Awaitable[R]],
    ) -> R:
        """
        Rewrite ``context.command`` in place, then adopt the spawned pid.
        """
        probe = active_probe()
        context.command = wrap_command(
            context.command,
            context.cwd,
            # Injected only when nothing local is watching this task: two
            # samplers appending to one log would interleave their rows.
            sampler=probe is None or probe.writes_own_log,
        )
        result = await call_next()
        if isinstance(result, ChannelProcess):
            attach_pid(result.pid)
        return result
