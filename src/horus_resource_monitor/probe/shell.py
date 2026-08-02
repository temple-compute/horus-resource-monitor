# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
The universal fallback: the sampler that runs on the host, in POSIX ``sh``.

Whenever the work is a process tree the orchestrator cannot see — SSH, Slurm,
a provisioned cloud machine — nothing local can walk it, so the measuring is
done where the task is and read back over the channel. The script is injected
into the command by
:mod:`~horus_resource_monitor.middleware.command_instrument` and dies with it;
this probe only reads what it leaves behind.
"""

from typing import Any, ClassVar

from horus_runtime.core.resources import ProcessTreeScope, ResourceScope
from horus_runtime.core.target.base import BaseTarget
from pydantic import PrivateAttr

from horus_resource_monitor.probe.base import BaseResourceProbe
from horus_resource_monitor.wrapper import SAMPLES_FILE, parse_samples


class ShellSamplerProbe(BaseResourceProbe):
    """
    Reads back the on-host sampler's log.

    Lowest priority: it works everywhere but samples no faster than once a
    second (``date +%s`` is the only clock POSIX ``sh`` guarantees), so any
    probe that can see the processes directly is preferred.
    """

    kind: str = "shell_sampler"
    priority: ClassVar[int] = 10
    writes_own_log: ClassVar[bool] = True

    _emitted: int = PrivateAttr(default=0)

    @classmethod
    def supports(cls, scope: ResourceScope, target: BaseTarget) -> bool:
        """Any process tree at all, reachable or not."""
        del target
        return isinstance(scope, ProcessTreeScope)

    async def drain(self) -> list[dict[str, Any]]:
        """
        Read the log over the channel and return the rows not yet returned.

        The whole file is re-read and re-parsed each time rather than seeking
        to an offset: ``cpu_pct`` is a difference between consecutive rows, so
        a reader that started mid-file would get the first row of every batch
        wrong. The log is a few tens of bytes per second, so re-reading it is
        cheaper than being subtly wrong.
        """
        if self._task is None:
            return []
        path = f"{self._task.side_artifacts_dir}/{SAMPLES_FILE}"
        try:
            raw = await self._task.target.get_file(path)
        except Exception:
            return []  # not written yet, or no sampler on this host

        rows = parse_samples(raw.decode("utf-8", "replace"))
        fresh = rows[self._emitted :]
        self._emitted = len(rows)
        return fresh
