"""Implementation of diarization service using Resemblyzer and SileroVAD."""

import io
from collections.abc import AsyncIterator
from functools import cached_property
from operator import itemgetter

import librosa
import numpy as np
import torch
from aiofiles.threadpool.binary import AsyncBufferedReader
from resemblyzer import VoiceEncoder  # pyright: ignore[reportMissingTypeStubs]
from silero_vad import (  # pyright: ignore[reportMissingTypeStubs]
    get_speech_timestamps,  # pyright: ignore[reportUnknownVariableType]
    load_silero_vad,
)
from sklearn.cluster import AgglomerativeClustering  # pyright: ignore[reportMissingTypeStubs]

from infrastructure.execution.interfaces import TaskExecutor

from .interfaces import DiarizationService, SpeakerSegment


class ResemblyzerWithSileroVADDiarizationService(DiarizationService):
    __MIN_SEGMENT_LENGTH = 0.3
    __SAMPLE_RATE = 16000

    def __init__(self, executor: TaskExecutor) -> None:
        """Configure diarization without loading the models."""
        self._executor = executor

    @cached_property
    def _encoder(self) -> VoiceEncoder:
        return VoiceEncoder("cpu")

    @cached_property
    def _vad(self) -> object:
        return load_silero_vad(onnx=True)  # pyright: ignore[reportUnknownVariableType]

    def _diarize(self, audio_bytes: bytes, n_speakers: int | None) -> list[SpeakerSegment]:
        wav, _ = librosa.load(io.BytesIO(audio_bytes), sr=self.__SAMPLE_RATE, mono=True)
        speech_timestamps = get_speech_timestamps(  # pyright: ignore[reportUnknownVariableType]
            torch.from_numpy(wav).float(),  # pyright: ignore[reportUnknownMemberType]
            self._vad,
            return_seconds=True,
        )

        embeddings = []
        intervals: list[tuple[float, float]] = []
        need_samples_count = int(self.__SAMPLE_RATE * 0.4)
        for start, end in map(itemgetter("start", "end"), speech_timestamps):  # pyright: ignore[reportUnknownArgumentType]
            segment = wav[int(start * self.__SAMPLE_RATE) : int(end * self.__SAMPLE_RATE)]
            if len(segment) < need_samples_count:
                segment = np.pad(segment, (0, need_samples_count - len(segment)))

            embeddings.append(self._encoder.embed_utterance(segment))  # pyright: ignore[reportUnknownMemberType]
            intervals.append((start, end))

        labels = []
        if len(intervals) > 1:
            clustering = AgglomerativeClustering(
                n_clusters=n_speakers,  # pyright: ignore[reportArgumentType]
                distance_threshold=0.90 if n_speakers is None else None,
            )
            labels = clustering.fit_predict(np.array(embeddings))  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType, reportUnknownArgumentType]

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
