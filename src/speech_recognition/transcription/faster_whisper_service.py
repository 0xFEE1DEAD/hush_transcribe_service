"""Faster whisper implementation for transcription service."""

import io
from collections.abc import AsyncIterator
from functools import cached_property

from aiofiles.threadpool.binary import AsyncBufferedReader
from faster_whisper import WhisperModel  # type: ignore  # noqa: PGH003

from infrastructure.execution.interfaces import TaskExecutor

from .interfaces import SpeechWord, TranscriptionService


class FasterWhisperTranscriptionService(TranscriptionService):
    def __init__(self, executor: TaskExecutor, device: str = "auto") -> None:
        """Configure transcription without loading the model."""
        self._executor = executor
        self._device = device

    @cached_property
    def _model(self) -> WhisperModel:
        return WhisperModel("models/medium", device=self._device)

    def _transcribe(self, data: bytes) -> list[SpeechWord]:
        segments, _ = self._model.transcribe(  # pyright: ignore[reportUnknownMemberType]
            io.BytesIO(data),
            word_timestamps=True,
            vad_filter=True,
        )
        return [
            SpeechWord((word.start, word.end), word.word)
            for segment in segments
            if segment.words
            for word in segment.words
        ]

    async def transcribe(self, file: AsyncBufferedReader) -> AsyncIterator[SpeechWord]:
        """Recognize speech and yield timestamped words."""
        words = await self._executor.execute(self._transcribe, await file.read())
        for word in words:
            yield word
