"""Coalesce worker updates and edit one Telegram message per request."""

import asyncio
from contextlib import asynccontextmanager
from functools import partial
from threading import Lock
from typing import TYPE_CHECKING

from aiogram.exceptions import TelegramAPIError

from speech_recognition.pipeline.stages import DEFAULT_PIPELINE_STAGES

from .progress_formatter import Outcome, TelegramProgressFormatter

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

    from aiogram.types import Message

    from shared.logging.interfaces import Logger
    from shared.progress.reporter import HierarchicalProgressReporter


class TelegramProgressObserver:
    def __init__(self, message: Message, logger: Logger, interval_seconds: float = 2.0) -> None:
        """Bind a single request's status message."""
        self._message = message
        self._logger = logger
        self._interval = interval_seconds
        self._formatter = TelegramProgressFormatter()
        self._last_text: str | None = None
        self._ready = asyncio.Event()
        self._closed = asyncio.Event()
        self._lock = Lock()
        self._pending = False
        self._values: dict[str, float] = {}
        self._total = 0.0

    async def _edit(self, text: str) -> None:
        if text == self._last_text:
            return
        try:
            await self._message.edit_text(text)
        except TelegramAPIError as exc:
            self._logger.warning("Could not edit progress message", exc_info=exc)
        else:
            self._last_text = text

    async def _deliver(self) -> None:
        while not self._closed.is_set():
            await self._ready.wait()
            self._ready.clear()
            with self._lock:
                self._pending = False
                values, total = self._values, self._total
            if self._closed.is_set():
                return
            await self._edit(self._formatter.format(values, total))
            try:
                async with asyncio.timeout(self._interval):
                    await self._closed.wait()
            except TimeoutError:
                pass

    @asynccontextmanager
    async def observe(self, reporter: HierarchicalProgressReporter) -> AsyncGenerator[None]:
        """Collect local fractions before each root callback and flush on exit."""
        loop = asyncio.get_running_loop()
        values: dict[str, float] = {}
        for stage in DEFAULT_PIPELINE_STAGES:
            for node in (stage, *stage.stages):
                reporter.subscribe(partial(values.__setitem__, node.key), node.key)

        def publish(total: float) -> None:
            with self._lock:
                if self._closed.is_set():
                    return
                self._values, self._total = values.copy(), total
                if not self._pending:
                    self._pending = True
                    loop.call_soon_threadsafe(self._ready.set)

        reporter.subscribe(publish)
        task = asyncio.create_task(self._deliver())
        outcome = Outcome.FAILED
        try:
            yield
            outcome = Outcome.COMPLETED
        except asyncio.CancelledError:
            outcome = Outcome.CANCELLED
            raise
        finally:
            with self._lock:
                self._closed.set()
            self._ready.set()
            await task
            await self._edit(self._formatter.format(self._values, self._total, outcome))
