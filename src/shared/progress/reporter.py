"""Thread-safe weighted progress, independent of execution order."""

from asyncio import CancelledError
from collections import deque
from contextlib import suppress
from math import fsum
from threading import Lock
from typing import TYPE_CHECKING

from .interfaces import ProgressObserver, ProgressReporter

if TYPE_CHECKING:
    from collections.abc import Sequence

    from shared.logging.interfaces import Logger

    from .models import Stage

_TOTAL_WEIGHT = 100


class _Notifications:
    """Serialize delivery across the tree without holding the state lock during callbacks."""

    def __init__(self, logger: Logger) -> None:
        self._logger = logger
        self.lock = Lock()
        self.pending: deque[tuple[ProgressObserver, float]] = deque()
        self.delivering = False

    def _notify(self, observer: ProgressObserver, value: float) -> None:
        try:
            observer(value)
        except Exception as exc:
            # A broken log handler must not interrupt progress delivery either.
            with suppress(Exception):
                self._logger.exception("Progress observer failed", exc_info=exc)

    def drain(self) -> None:
        cancellation: CancelledError | None = None
        try:
            while True:
                with self.lock:
                    if not self.pending:
                        self.delivering = False
                        break
                    observer, value = self.pending.popleft()
                try:
                    self._notify(observer, value)
                except CancelledError as exc:
                    # Finish queued notifications before handing cancellation back to the caller.
                    cancellation = exc
        except BaseException:
            with self.lock:
                self.delivering = False
            raise
        if cancellation is not None:
            raise cancellation


class _Node:
    def __init__(self, notifications: _Notifications, parent: _Node | None) -> None:
        self.parent = parent
        self.notifications = notifications
        self.observers: list[ProgressObserver] = []
        self.value: float | None = None
        self.children: list[tuple[float, _Node]] = []

    def publish(self, value: float) -> None:
        if self.children or not 0 <= value <= 1:
            msg = "Expected a leaf fraction in [0, 1]"
            raise ValueError(msg)
        notifications = self.notifications
        with notifications.lock:
            if self.value is not None and value <= self.value:
                return
            current = float(value)
            node: _Node | None = self
            while node is not None:
                if node.children:
                    current = fsum(weight * (child.value or 0.0) for weight, child in node.children) / _TOTAL_WEIGHT
                node.value = current
                for observer in node.observers:
                    notifications.pending.append((observer, current))
                node = node.parent
            if notifications.delivering:
                return
            notifications.delivering = True
        notifications.drain()


class HierarchicalProgressReporter(ProgressReporter):
    """Report or subscribe within a weighted progress tree for one run."""

    def __init__(
        self,
        stages: Sequence[Stage],
        logger: Logger,
        *,
        _parent: HierarchicalProgressReporter | None = None,
    ) -> None:
        """Build a tree with unique stage IDs and sibling weights totalling 100."""
        if (stages or _parent is None) and fsum(s.weight for s in stages) != _TOTAL_WEIGHT:
            msg = "Stage weights must sum to 100 at every level"
            raise ValueError(msg)
        parent = _parent._node if _parent else None  # noqa: SLF001
        self._node = _Node(parent.notifications if parent else _Notifications(logger), parent)
        self._descendants: dict[str, HierarchicalProgressReporter] = {}
        for stage in stages:
            child = HierarchicalProgressReporter(stage.stages, logger, _parent=self)
            self._node.children.append((stage.weight, child._node))
            for key, reporter in ((stage.key, child), *child._descendants.items()):
                if key in self._descendants:
                    msg = f"Duplicate stage: {key}"
                    raise ValueError(msg)
                self._descendants[key] = reporter

    def child(self, key: str) -> HierarchicalProgressReporter:
        """Return the existing reporter for a descendant, or raise KeyError."""
        return self._descendants[key]

    def subscribe(self, observer: ProgressObserver, key: str | None = None) -> None:
        """Subscribe to future measurements on this node or a descendant.

        Callbacks run in FIFO order on the active reporting thread, outside the tree lock.
        They should be fast and nonblocking. Concurrent reports may return before delivery.
        """
        if key is not None:
            self.child(key).subscribe(observer)
            return
        with self._node.notifications.lock:
            self._node.observers.append(observer)

    def report(self, progress: float, stage: str | None = None) -> None:
        """Publish a new leaf measurement to its observers, then to its ancestors."""
        if stage is None:
            self._node.publish(progress)
        else:
            self.child(stage).report(progress)
