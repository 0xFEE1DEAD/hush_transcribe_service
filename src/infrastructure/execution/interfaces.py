"""Execution contract for blocking operations."""

from collections.abc import Callable
from typing import ParamSpec, Protocol, TypeVar

P = ParamSpec("P")
R = TypeVar("R")


class TaskExecutor(Protocol):
    async def execute(self, func: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Run blocking calls serially without blocking the event loop."""
        ...
