"""Telegram formatting and delivery without API requests."""

import asyncio
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock

import pytest
from aiogram.exceptions import TelegramAPIError

from shared.progress.reporter import HierarchicalProgressReporter
from speech_recognition.diarization.stages import DiarizationStage
from speech_recognition.pipeline.stages import DEFAULT_PIPELINE_STAGES, PipelineStage
from telegram_integration.progress_observer import TelegramProgressObserver


class TestTelegramProgressObserver(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.message = AsyncMock()
        self.logger = Mock()
        self.observer = TelegramProgressObserver(self.message, self.logger, interval_seconds=60)
        self.tree = HierarchicalProgressReporter(DEFAULT_PIPELINE_STAGES, self.logger)

    async def test_coalesces_worker_burst_and_flushes_final_state(self) -> None:
        async with asyncio.timeout(2), self.observer.observe(self.tree):
            self.tree.report(1, PipelineStage.PREPARATION)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            for i in range(10):
                await asyncio.to_thread(self.tree.report, i / 10, PipelineStage.TRANSCRIPTION)
            self.message.edit_text.assert_awaited_once()
            self.tree.report(1, PipelineStage.TRANSCRIPTION)
            for stage in DiarizationStage:
                self.tree.report(1, stage)
            self.tree.report(1, PipelineStage.OUTPUT)
        text = self.message.edit_text.await_args.args[0]
        assert "100%" in text
        assert "✅ Готово" in text

    async def test_cancelled_observer_ignores_late_measurements(self) -> None:
        async def cancel() -> None:
            async with self.observer.observe(self.tree):
                self.tree.report(0.5, DiarizationStage.EMBEDDING_EXTRACTION)
                raise asyncio.CancelledError

        with pytest.raises(asyncio.CancelledError):
            await cancel()
        await asyncio.to_thread(self.tree.report, 1, DiarizationStage.EMBEDDING_EXTRACTION)
        self.message.edit_text.assert_awaited_once()
        text = self.message.edit_text.await_args.args[0]
        assert "Анализ голосов — 50%" in text
        assert "отменена" in text

    async def test_rejected_edit_does_not_disable_final_error_notification(self) -> None:
        error = TelegramAPIError(Mock(), "unavailable")
        self.message.edit_text.side_effect = [error, None]

        async def fail() -> None:
            async with self.observer.observe(self.tree):
                self.tree.report(0.5, PipelineStage.TRANSCRIPTION)
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                raise RuntimeError

        with pytest.raises(RuntimeError):
            await fail()
        self.logger.warning.assert_called_once_with("Could not edit progress message", exc_info=error)
        text = self.message.edit_text.await_args.args[0]
        assert "Распознавание речи — 50%" in text
        assert "Ошибка" in text
