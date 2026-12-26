"""Whisper adapter tests without model weights."""

from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

import pytest

from infrastructure.execution.thread_task_executor import ThreadTaskExecutor
from speech_recognition.transcription import faster_whisper_service as whisper
from speech_recognition.transcription.interfaces import SpeechWord


class TestFasterWhisperTranscriptionService(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.model = self.enterContext(patch.object(whisper, "WhisperModel"))
        executor = await self.enterAsyncContext(ThreadTaskExecutor())
        self.service = whisper.FasterWhisperTranscriptionService(executor, device="cpu")
        self.file = AsyncMock()
        self.file.read.return_value = b"audio"

    async def _words(self) -> list[SpeechWord]:
        return [word async for word in self.service.transcribe(self.file)]

    async def test_flattens_segments_and_preserves_whitespace(self) -> None:
        segments = [
            SimpleNamespace(words=[SimpleNamespace(start=0, end=1, word="Hello")]),
            SimpleNamespace(words=None),
            SimpleNamespace(words=[SimpleNamespace(start=1, end=2, word=" world")]),
        ]
        transcribe = self.model.return_value.transcribe
        transcribe.return_value = iter(segments), None
        assert await self._words() == [SpeechWord((0, 1), "Hello"), SpeechWord((1, 2), " world")]
        assert transcribe.call_args.args[0].getvalue() == b"audio"
        assert transcribe.call_args.kwargs == {"word_timestamps": True, "vad_filter": True}

    async def test_loads_model_once_on_first_request(self) -> None:
        self.model.assert_not_called()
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
