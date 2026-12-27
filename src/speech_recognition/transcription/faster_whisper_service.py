"""Faster whisper implementation for transcription service."""

import io
from functools import cached_property
from typing import TYPE_CHECKING

from faster_whisper import WhisperModel  # type: ignore  # noqa: PGH003

from .interfaces import SpeechWord, TranscriptionService

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from aiofiles.threadpool.binary import AsyncBufferedReader

    from infrastructure.execution.interfaces import TaskExecutor
    from shared.progress.interfaces import ProgressReporter


class WhisperModelProvider:
    def __init__(self, device: str = "auto") -> None:
        """Share one lazy model across requests on the serial executor."""
        self._device = device

    def preload(self) -> None:
        """Populate the model cache before accepting requests."""
        _ = self.model

    @cached_property
    def model(self) -> WhisperModel:
        """Load Whisper on first access."""
        return WhisperModel("models/medium", device=self._device)


class FasterWhisperTranscriptionService(TranscriptionService):
    def __init__(self, executor: TaskExecutor, provider: WhisperModelProvider, reporter: ProgressReporter) -> None:
        """Bind this request to a shared inference worker and model."""
        self._executor = executor
        self._provider = provider
        self._reporter = reporter

    def _transcribe(self, data: bytes) -> list[SpeechWord]:
        self._reporter.report(0.0)
        segments, info = self._provider.model.transcribe(  # pyright: ignore[reportUnknownMemberType]
            io.BytesIO(data),
            word_timestamps=True,
            vad_filter=True,
        )
        result: list[SpeechWord] = []
        fraction = 0.0
        for segment in segments:
            if segment.words:
                result.extend(SpeechWord((word.start, word.end), word.word) for word in segment.words)
            if info.duration > 0:
                fraction = max(fraction, min(segment.end / info.duration, 1.0))
                self._reporter.report(fraction)
        if fraction < 1:
            self._reporter.report(1.0)
        return result

    async def transcribe(self, file: AsyncBufferedReader) -> AsyncIterator[SpeechWord]:
        """Recognize speech and yield timestamped words."""
        words = await self._executor.execute(self._transcribe, await file.read())
        for word in words:
            yield word
