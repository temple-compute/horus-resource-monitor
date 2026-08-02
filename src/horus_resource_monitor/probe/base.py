# Copyright (C) 2026 YOUR_ORGANIZATION_NAME
# Licensed under the MIT License. See LICENSE for details.
"""
The probe abstraction: how a task's usage is watched, chosen by *where* it
runs.

A probe is selected from the ``ResourceScope`` its executor declared, never
from the executor's ``kind``.
That is the whole point of the indirection: an executor written after this
plugin is measured correctly as long as it answers the scope question, and
nothing here needs to learn about it.

Probes are an :class:`AutoRegistry` hierarchy under the
``horus.resource_probe`` entry point, so a third-party plugin can contribute a
probe for a scope kind the runtime has never heard of.
"""

import asyncio
import contextlib
import time
from abc import abstractmethod
from typing import TYPE_CHECKING, Any, ClassVar

from horus_runtime.core.resources import ResourceScope
from horus_runtime.core.target.base import BaseTarget
from horus_runtime.logging import horus_logger
from horus_runtime.registry.auto_registry import AutoRegistry
from pydantic import PrivateAttr

from horus_resource_monitor.i18n import tr as _
from horus_resource_monitor.wrapper import ATTR_EXACT

if TYPE_CHECKING:
    from horus_runtime.core.task.base import BaseTask

#: Sampling cadence. A task shorter than the sampling period used to produce
#: an empty series, which is the one result a profiler must never give; so the
#: first seconds are sampled fast, then it settles down to a rate that can be
#: sustained for a task running for hours.
FAST_INTERVAL = 0.1
FAST_WINDOW = 3.0
SLOW_INTERVAL = 1.0

_PCT = 100.0


class BaseResourceProbe(AutoRegistry, entry_point="resource_probe"):
    """
    Watches one running task and yields resource samples.

    Lifecycle: :meth:`start`, then :meth:`drain` repeatedly while the task
    runs, then :meth:`stop` followed by a last :meth:`drain`. Every method is
    best-effort — a probe that cannot measure logs and yields nothing, because
    no measurement is worth failing a task over.
    """

    registry_key: ClassVar[str] = "kind"

    #: Defaulted so a probe can be constructed by class alone; every concrete
    #: probe overrides it, which is what registers it.
    kind: str = ""

    priority: ClassVar[int] = 0
    """
    Tie-break among probes that support the same scope; highest wins. A
    fallback that works everywhere sits low, a probe that measures one scope
    precisely sits high.
    """

    attribution: ClassVar[str] = ATTR_EXACT
    """
    Whether this probe's samples belong to the task alone. Stamped onto every
    sample so a consumer never has to guess.
    """

    writes_own_log: ClassVar[bool] = False
    """
    True when the probe's samples already reach the target's side-artifacts
    directory by themselves, so the caller must not write the log again.
    """

    _task: "BaseTask | None" = PrivateAttr(default=None)
    _scope: ResourceScope | None = PrivateAttr(default=None)

    @classmethod
    @abstractmethod
    def supports(cls, scope: ResourceScope, target: BaseTarget) -> bool:
        """
        True when this probe can measure work living in *scope*.

        *target* answers reachability only (``is_orchestrator_local``): a scope
        says what the work is, the target says whether we can touch it from
        here. Neither is the executor's type, and it must stay that way.
        """

    async def start(self, task: "BaseTask", scope: ResourceScope) -> None:
        """Begin watching *task*."""
        self._task = task
        self._scope = scope

    async def drain(self) -> list[dict[str, Any]]:
        """Return the samples taken since the last call."""
        return []

    async def stop(self) -> None:
        """Stop watching. Called exactly once, even when the task failed."""

    def attach_pid(self, pid: int) -> None:
        """
        Hand the probe the pid of the task's process, once it is known.

        The pid does not exist yet when the probe starts (the executor spawns
        it), so it arrives late, from the command middleware. Ignored by
        probes that do not need one.
        """
        del pid


class PollingProbe(BaseResourceProbe):
    """
    A probe that samples on a timer from the orchestrator.

    Subclasses only implement :meth:`_sample`; the loop, the adaptive cadence,
    the ``cpu_pct`` derivation and the failure swallowing live here.
    """

    # Left abstract on purpose: `_sample` and `supports` are unimplemented
    # here, which is what keeps this out of the registry.

    _rows: list[dict[str, Any]] = PrivateAttr(default_factory=list)
    _loop: asyncio.Task[None] | None = PrivateAttr(default=None)
    _prev: tuple[float, float] | None = PrivateAttr(default=None)

    @abstractmethod
    async def _sample(self) -> dict[str, Any] | None:
        """
        Take one sample, or return ``None`` when there is nothing to measure
        yet (or any more).
        """

    async def start(self, task: "BaseTask", scope: ResourceScope) -> None:
        """Start the sampling loop."""
        await super().start(task, scope)
        self._loop = asyncio.create_task(self._run())

    async def stop(self) -> None:
        """Cancel the sampling loop and wait for it to unwind."""
        if self._loop is None:
            return
        self._loop.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await self._loop
        self._loop = None

    async def drain(self) -> list[dict[str, Any]]:
        """Hand over the accumulated samples and forget them."""
        rows, self._rows = self._rows, []
        return rows

    def interval(self, elapsed: float) -> float:
        """Seconds to wait before the next sample, *elapsed* into the run."""
        return FAST_INTERVAL if elapsed < FAST_WINDOW else SLOW_INTERVAL

    async def _run(self) -> None:
        """Sample until cancelled."""
        started = time.monotonic()
        while True:
            await asyncio.sleep(self.interval(time.monotonic() - started))
            await self.sample_once()

    async def sample_once(self) -> None:
        """
        Take one sample and record it, swallowing any failure.

        Public because the very first sample is taken the instant the pid is
        known rather than one tick later: a task can be over before the loop
        wakes up, and an empty series would be the wrong answer.
        """
        try:
            row = await self._sample()
        except Exception as exc:
            horus_logger.log.debug(
                _("Resource probe %(kind)s failed to sample: %(err)s")
                % {"kind": self.kind, "err": exc}
            )
            return
        self.record(row)

    def record(self, row: dict[str, Any] | None) -> None:
        """Stamp and keep one sample; ``None`` means there was nothing."""
        if row is None:
            return
        row.setdefault("attribution", self.attribution)
        self._add_cpu_pct(row)
        self._rows.append(row)

    def _add_cpu_pct(self, row: dict[str, Any]) -> None:
        """
        Derive %CPU from the change in cumulative CPU seconds.

        Computed here, not by the reader of the log, because these samples have
        sub-second timestamps: differentiating them at source is where the
        resolution actually is.
        """
        now, cpu = float(row["t"]), float(row["cpu_s"])
        row.setdefault("cpu_pct", 0.0)
        if self._prev is not None and now > self._prev[0]:
            row["cpu_pct"] = max(
                0.0, (cpu - self._prev[1]) / (now - self._prev[0]) * _PCT
            )
        self._prev = (now, cpu)


def select_probe(
    scope: ResourceScope, target: BaseTarget
) -> BaseResourceProbe | None:
    """
    Instantiate the best probe for *scope*, or ``None`` when nothing supports
    it.

    "Best" is the highest :attr:`~BaseResourceProbe.priority` among the probes
    that say they support the scope.
    """
    candidates = [
        cls
        for cls in BaseResourceProbe.registry.values()
        if _supports(cls, scope, target)
    ]
    if not candidates:
        horus_logger.log.debug(
            _("No resource probe supports scope %(kind)s")
            % {"kind": scope.kind}
        )
        return None
    return max(candidates, key=lambda cls: cls.priority)()


def _supports(
    cls: type[BaseResourceProbe], scope: ResourceScope, target: BaseTarget
) -> bool:
    """Ask whether a probe supports *scope*; a raised error means no."""
    try:
        return cls.supports(scope, target)
    except Exception as exc:
        horus_logger.log.debug(
            _("Resource probe %(cls)s failed to answer supports(): %(err)s")
            % {"cls": cls.__name__, "err": exc}
        )
        return False
