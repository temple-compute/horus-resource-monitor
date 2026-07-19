# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
Command-injection half of the resource monitor.

Registered under the ``horus.middleware.target_command`` entry point, this
middleware rewrites the task command (for every target type, local or remote)
to wrap it with on-host instrumentation. It does **not** read the results here:
a detached ``run_command`` returns before the job finishes, so the result files
are read later by :mod:`.task_resources` once the task has completed.
"""

from horus_runtime.middleware.target_command import (
    TargetCommandMiddleware,
    TargetCommandMiddlewareContext,
)

from horus_resource_monitor.wrapper import wrap_command


class ResourceCommandMiddleware(TargetCommandMiddleware):
    """
    Wrap the outgoing command with resource instrumentation.
    """

    async def before(self, context: TargetCommandMiddlewareContext) -> None:
        """
        Rewrite ``context.command`` in place with the instrumented command.
        """
        context.command = wrap_command(context.command, context.cwd)
