"""Diarization tests with deterministic timestamps and embeddings."""

from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

import numpy as np
import pytest

from infrastructure.execution.thread_task_executor import ThreadTaskExecutor
from speech_recognition.diarization import resemblyzer_with_silero_vad_diarization_service as diarization
from speech_recognition.diarization.interfaces import SpeakerSegment
from speech_recognition.diarization.stages import DiarizationStage


class TestResemblyzerWithSileroVADDiarizationService(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        audio = self.enterContext(patch.object(diarization, "librosa"))
        audio.load.return_value = np.ones(32000), 16000
        self.encoder = self.enterContext(patch.object(diarization, "VoiceEncoder"))
        self.encoder.return_value.embed_utterance.return_value = [1.0, 0.0]
        self.vad = self.enterContext(patch.object(diarization, "load_silero_vad"))
        self.timestamps = self.enterContext(patch.object(diarization, "get_speech_timestamps"))
        self.cluster = self.enterContext(patch.object(diarization, "AgglomerativeClustering"))
        executor = await self.enterAsyncContext(ThreadTaskExecutor())
        self.reporter = Mock()
        self.service = diarization.ResemblyzerWithSileroVADDiarizationService(
            executor, diarization.DiarizationModelProvider(), self.reporter,
        )

    async def _segments(self, speakers: int | None = None) -> list[SpeakerSegment]:
        audio = AsyncMock()
        audio.read.return_value = b"audio"
        return [segment async for segment in self.service.get_segments_from_file(audio, speakers)]

    def test_preload_caches_both_models(self) -> None:
        models = diarization.DiarizationModelProvider()
        models.preload()
        self.vad.assert_called_once_with(onnx=True)
        self.encoder.assert_called_once_with("cpu")
        models.preload()
        self.vad.assert_called_once()
        self.encoder.assert_called_once()

    async def test_silence_skips_encoder_and_clustering(self) -> None:
        self.vad.assert_not_called()
        self.timestamps.return_value = []
        assert await self._segments() == []
        self.encoder.assert_not_called()
        self.cluster.assert_not_called()

    async def test_pads_single_segment_without_clustering(self) -> None:
        self.timestamps.return_value = [{"start": 0, "end": 0.35}]
        assert await self._segments() == [SpeakerSegment(time=(0, 0.35), key="SPEAKER_UNKNOWN")]
        samples = self.encoder.return_value.embed_utterance.call_args.args[0]
        np.testing.assert_array_equal(samples, np.r_[np.ones(5600), np.zeros(800)])
        self.cluster.assert_not_called()

    async def test_filters_short_segments_without_shifting_labels(self) -> None:
        self.timestamps.return_value = [{"start": 0, "end": 0.2}, {"start": 1, "end": 2}]
        self.cluster.return_value.fit_predict.return_value = [0, 1]
        assert await self._segments(2) == [SpeakerSegment(time=(1, 2), key="SPEAKER_1")]
        self.cluster.assert_called_once_with(n_clusters=2, distance_threshold=None)

    async def test_auto_clustering_and_model_reuse(self) -> None:
        self.timestamps.return_value = [{"start": 0, "end": 1}, {"start": 1, "end": 2}]
        self.cluster.return_value.fit_predict.return_value = [1, 0]
        for _ in range(2):
            assert [segment.key for segment in await self._segments()] == ["SPEAKER_1", "SPEAKER_0"]
        self.cluster.assert_called_with(n_clusters=None, distance_threshold=0.90)
        self.encoder.assert_called_once_with("cpu")
        self.vad.assert_called_once_with(onnx=True)

    async def test_reports_embedding_progress_within_diarization(self) -> None:
        self.timestamps.return_value = [{"start": 0, "end": 1}, {"start": 1, "end": 2}]
        self.cluster.return_value.fit_predict.return_value = [0, 1]
        audio = AsyncMock()
        audio.read.return_value = b"audio"
        async for _ in self.service.get_segments_from_file(audio):
            pass
        assert [item.args for item in self.reporter.report.call_args_list] == [
            (0, DiarizationStage.AUDIO_LOADING),
            (1, DiarizationStage.AUDIO_LOADING),
            (0, DiarizationStage.VOICE_ACTIVITY_DETECTION),
            (1, DiarizationStage.VOICE_ACTIVITY_DETECTION),
            (0, DiarizationStage.EMBEDDING_EXTRACTION),
            (0.5, DiarizationStage.EMBEDDING_EXTRACTION),
            (1, DiarizationStage.EMBEDDING_EXTRACTION),
            (0, DiarizationStage.CLUSTERING),
            (1, DiarizationStage.CLUSTERING),
        ]

    async def test_propagates_audio_decoding_error(self) -> None:
        self.timestamps.side_effect = ValueError("invalid waveform")
        with pytest.raises(ValueError, match="invalid waveform"):
            await self._segments()
