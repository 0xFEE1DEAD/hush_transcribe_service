"""Whisper adapter tests without model weights."""

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, call, patch

import pytest

from infrastructure.execution.thread_task_executor import ThreadTaskExecutor
from speech_recognition.transcription import faster_whisper_service as whisper
from speech_recognition.transcription.interfaces import SpeechWord


class TestFasterWhisperTranscriptionService(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.model = self.enterContext(patch.object(whisper, "WhisperModel"))
        self.executor = await self.enterAsyncContext(ThreadTaskExecutor())
        self.provider = whisper.WhisperModelProvider(device="cpu")
        self.reporter = Mock()
        self.service = whisper.FasterWhisperTranscriptionService(self.executor, self.provider, self.reporter)
        self.file = AsyncMock()
        self.file.read.return_value = b"audio"

    async def _words(self) -> list[SpeechWord]:
        return [word async for word in self.service.transcribe(self.file)]

    async def test_flattens_segments_and_preserves_whitespace(self) -> None:
        segments = [
            SimpleNamespace(end=1, words=[SimpleNamespace(start=0, end=1, word="Hello")]),
            SimpleNamespace(end=1.1, words=None),
            SimpleNamespace(end=2, words=[SimpleNamespace(start=1, end=2, word=" world")]),
        ]
        transcribe = self.model.return_value.transcribe
        transcribe.return_value = iter(segments), SimpleNamespace(duration=3)
        words = await self._words()
        assert words == [SpeechWord((0, 1), "Hello"), SpeechWord((1, 2), " world")]
        assert self.reporter.report.call_args_list == [call(end / 3) for end in (0, 1, 1.1, 2, 3)]
        assert transcribe.call_args.args[0].getvalue() == b"audio"
        assert transcribe.call_args.kwargs == {"word_timestamps": True, "vad_filter": True}

    async def test_requests_share_model_but_not_reporters(self) -> None:
        other_reporter = Mock()
        other = whisper.FasterWhisperTranscriptionService(self.executor, self.provider, other_reporter)
        self.model.return_value.transcribe.side_effect = [
            ([SimpleNamespace(end=end, words=None)], SimpleNamespace(duration=10)) for end in (3, 7)
        ]
        await self._words()
        assert [word async for word in other.transcribe(self.file)] == []
        self.model.assert_called_once()
        assert self.reporter.report.call_args_list == [call(0), call(0.3), call(1)]
        assert other_reporter.report.call_args_list == [call(0), call(0.7), call(1)]

    async def test_requests_reuse_preloaded_model(self) -> None:
        self.model.assert_not_called()
        await self.executor.execute(self.provider.preload)
        self.model.assert_called_once_with("models/medium", device="cpu")
        self.model.return_value.transcribe.return_value = [], None
        assert await self._words() == []
        assert await self._words() == []
        self.model.assert_called_once_with("models/medium", device="cpu")

    async def test_retries_after_load_error(self) -> None:
        model = self.model.return_value
        model.transcribe.return_value = [], None
        self.model.side_effect = [OSError("model unavailable"), model]
        with pytest.raises(OSError, match="model unavailable"):
            await self._words()
        assert await self._words() == []
