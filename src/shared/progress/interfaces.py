"""Local progress contracts for producers and subscribers."""

from collections.abc import Callable
from typing import Protocol

ProgressObserver = Callable[[float], None]


class ProgressReporter(Protocol):
    def report(self, progress: float, stage: str | None = None) -> None:
        """Report a fraction in [0, 1] from any thread.

        Omit stage only when bound to a leaf. Otherwise specify a descendant leaf ID.
        The first zero marks the start of work. Duplicate and older measurements on
        the same leaf are ignored, even if submitted by different workers.

        Raises:
            KeyError: The stage is not a descendant of this reporter.
            ValueError: The target is not a leaf or the fraction is outside [0, 1].

        """
        ...
