"""Tests for serial inference execution."""

from threading import get_ident
from unittest import IsolatedAsyncioTestCase

import pytest

from infrastructure.execution.thread_task_executor import ThreadTaskExecutor


class TestThreadTaskExecutor(IsolatedAsyncioTestCase):
    async def test_reuses_worker_outside_event_loop(self) -> None:
        async with ThreadTaskExecutor() as executor:
            worker = await executor.execute(get_ident)
            assert worker != get_ident()
            assert await executor.execute(get_ident) == worker

    async def test_failure_does_not_stop_worker(self) -> None:
        async with ThreadTaskExecutor() as executor:
            with pytest.raises(ValueError, match="invalid literal"):
                await executor.execute(int, "wrong", base=10)
            expected = 2
            assert await executor.execute(int, "10", base=2) == expected

    async def test_rejects_work_after_shutdown(self) -> None:
        async with ThreadTaskExecutor() as executor:
            await executor.execute(get_ident)
        with pytest.raises(RuntimeError, match="shutdown"):
            await executor.execute(get_ident)
