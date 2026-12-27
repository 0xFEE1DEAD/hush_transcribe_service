"""Single-worker executor for stateful models."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import TYPE_CHECKING, Self

from .interfaces import P, R, TaskExecutor

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType


class ThreadTaskExecutor(TaskExecutor):
    def __init__(self) -> None:
        """Reserve one worker, started lazily on the first submission."""
        self._pool = ThreadPoolExecutor(max_workers=1)

    async def execute(self, func: Callable[P, R], /, *args: P.args, **kwargs: P.kwargs) -> R:
        """Submit a blocking call to the worker."""
        return await asyncio.get_running_loop().run_in_executor(self._pool, partial(func, *args, **kwargs))

    async def __aenter__(self) -> Self:
        """Return this executor."""
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Wait for running work and discard pending calls."""
        await asyncio.to_thread(self._pool.shutdown, cancel_futures=True)
