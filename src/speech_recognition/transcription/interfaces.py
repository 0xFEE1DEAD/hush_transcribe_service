"""Contains interfaces for transcription module."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from aiofiles.threadpool.binary import AsyncBufferedReader


@dataclass(frozen=True)
class SpeechWord:
    """Word and timestamp."""

    time: tuple[float, float]
    word: str


class TranscriptionService(Protocol):
    """Service for transcription speech in wav file."""

    def transcribe(self, file: AsyncBufferedReader) -> AsyncIterator[SpeechWord]:
        """Transcribe speech from wav file."""
        ...
