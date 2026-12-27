"""Implementation of diarization service using Resemblyzer and SileroVAD."""

import io
from functools import cached_property
from operator import itemgetter
from typing import TYPE_CHECKING

import librosa
import numpy as np
import torch
from resemblyzer import VoiceEncoder  # pyright: ignore[reportMissingTypeStubs]
from silero_vad import (  # pyright: ignore[reportMissingTypeStubs]
    get_speech_timestamps,  # pyright: ignore[reportUnknownVariableType]
    load_silero_vad,
)
from sklearn.cluster import AgglomerativeClustering  # pyright: ignore[reportMissingTypeStubs]

from .interfaces import DiarizationService, SpeakerSegment
from .stages import DiarizationStage

if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from aiofiles.threadpool.binary import AsyncBufferedReader

    from infrastructure.execution.interfaces import TaskExecutor
    from shared.progress.interfaces import ProgressReporter


class DiarizationModelProvider:
    """Share lazy models across requests on the serial diarization executor."""

    def preload(self) -> None:
        """Load both models before accepting requests."""
        _ = self.vad, self.encoder

    @cached_property
    def encoder(self) -> VoiceEncoder:
        """Load the speaker encoder on first use."""
        return VoiceEncoder("cpu")

    @cached_property
    def vad(self) -> object:
        """Load the voice activity detector on first use."""
        return load_silero_vad(onnx=True)  # pyright: ignore[reportUnknownVariableType]


class ResemblyzerWithSileroVADDiarizationService(DiarizationService):
    __MIN_SEGMENT_LENGTH = 0.3
    __SAMPLE_RATE = 16000

    def __init__(self, executor: TaskExecutor, provider: DiarizationModelProvider, reporter: ProgressReporter) -> None:
        """Bind this request to shared models and a stage-specific reporter."""
        self._executor = executor
        self._provider = provider
        self._reporter = reporter

    def _diarize(self, audio_bytes: bytes, n_speakers: int | None) -> list[SpeakerSegment]:
        reporter = self._reporter
        reporter.report(0.0, DiarizationStage.AUDIO_LOADING)
        wav, _ = librosa.load(io.BytesIO(audio_bytes), sr=self.__SAMPLE_RATE, mono=True)
        reporter.report(1.0, DiarizationStage.AUDIO_LOADING)
        reporter.report(0.0, DiarizationStage.VOICE_ACTIVITY_DETECTION)
        speech_timestamps = get_speech_timestamps(  # pyright: ignore[reportUnknownVariableType]
            torch.from_numpy(wav).float(),  # pyright: ignore[reportUnknownMemberType]
            self._provider.vad,
            return_seconds=True,
        )

        reporter.report(1.0, DiarizationStage.VOICE_ACTIVITY_DETECTION)
        reporter.report(0.0, DiarizationStage.EMBEDDING_EXTRACTION)
        count = len(speech_timestamps)  # pyright: ignore[reportUnknownArgumentType]
        embeddings = []
        intervals: list[tuple[float, float]] = []
        need_samples_count = int(self.__SAMPLE_RATE * 0.4)
        for start, end in map(itemgetter("start", "end"), speech_timestamps):  # pyright: ignore[reportUnknownArgumentType]
            segment = wav[int(start * self.__SAMPLE_RATE) : int(end * self.__SAMPLE_RATE)]
            if len(segment) < need_samples_count:
                segment = np.pad(segment, (0, need_samples_count - len(segment)))

            embeddings.append(self._provider.encoder.embed_utterance(segment))  # pyright: ignore[reportUnknownMemberType]
            intervals.append((start, end))
            reporter.report(len(intervals) / count, DiarizationStage.EMBEDDING_EXTRACTION)

        if not count:
            reporter.report(1.0, DiarizationStage.EMBEDDING_EXTRACTION)
        reporter.report(0.0, DiarizationStage.CLUSTERING)
        labels = []
        if len(intervals) > 1:
            clustering = AgglomerativeClustering(
                n_clusters=n_speakers,  # pyright: ignore[reportArgumentType]
                distance_threshold=0.90 if n_speakers is None else None,
            )
            labels = clustering.fit_predict(np.array(embeddings))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]

        reporter.report(1.0, DiarizationStage.CLUSTERING)
        return [
            SpeakerSegment(
                time=(start, end),
                key=f"SPEAKER_{labels[i] if i < len(labels) else 'UNKNOWN'}",  # pyright: ignore[reportUnknownArgumentType]
            )
            for i, (start, end) in enumerate(intervals)
            if end - start > self.__MIN_SEGMENT_LENGTH
        ]

    async def get_segments_from_file(
        self,
        file: AsyncBufferedReader,
        n_speakers: int | None = None,
    ) -> AsyncIterator[SpeakerSegment]:
        """Yield speaker segments for the audio file."""
        segments = await self._executor.execute(self._diarize, await file.read(), n_speakers)
        for segment in segments:
            yield segment
