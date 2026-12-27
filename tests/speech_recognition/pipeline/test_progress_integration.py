"""Exercise real pipeline reporters and worker threads without model downloads."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, Mock, patch

import numpy as np
import pytest

from infrastructure.execution.thread_task_executor import ThreadTaskExecutor
from shared.progress.reporter import HierarchicalProgressReporter
from speech_recognition.diarization import resemblyzer_with_silero_vad_diarization_service as diarization
from speech_recognition.interval_storage.intervaltree_storage_service import IntervalTreeStorageService
from speech_recognition.pipeline.pipeline import TranscriptionPipeline
from speech_recognition.pipeline.stages import DEFAULT_PIPELINE_STAGES, PipelineStage
from speech_recognition.transcription.faster_whisper_service import FasterWhisperTranscriptionService

if TYPE_CHECKING:
    from io import BytesIO


class TestPipelineProgress(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.transcription = await self.enterAsyncContext(ThreadTaskExecutor())
        self.diarization = await self.enterAsyncContext(ThreadTaskExecutor())
        self.whisper = Mock()
        self.speakers = Mock()
        self.speakers.encoder.embed_utterance.return_value = [1.0, 0.0]
        self.whisper.model.transcribe.return_value = ([], SimpleNamespace(duration=2))
        audio = self.enterContext(patch.object(diarization, "librosa"))
        audio.load.return_value = np.ones(32000), 16000
        self.timestamps = self.enterContext(patch.object(diarization, "get_speech_timestamps"))
        cluster = self.enterContext(patch.object(diarization, "AgglomerativeClustering"))
        cluster.return_value.fit_predict.return_value = [0, 1]

    def _pipeline(self, data: bytes, totals: list[float]) -> TranscriptionPipeline:
        reporter = HierarchicalProgressReporter(DEFAULT_PIPELINE_STAGES, Mock())
        reporter.subscribe(totals.append)
        preparation = MagicMock()
        file = preparation.get_prepared_file.return_value.__aenter__.return_value
        file.read.return_value = data
        return TranscriptionPipeline(
            preparation=preparation,
            diarization=diarization.ResemblyzerWithSileroVADDiarizationService(
                self.diarization, self.speakers, reporter.child(PipelineStage.DIARIZATION),
            ),
            transcription=FasterWhisperTranscriptionService(
                self.transcription, self.whisper, reporter.child(PipelineStage.TRANSCRIPTION),
            ),
            interval_storage=IntervalTreeStorageService(),
            output=AsyncMock(),
            reporter=reporter,
        )

    async def test_empty_transcription_with_silence_or_speakers(self) -> None:
        for count in (0, 1, 2):
            with self.subTest(count=count):
                self.timestamps.return_value = [{"start": i, "end": i + 1} for i in range(count)]
                totals: list[float] = []
                await self._pipeline(b"audio", totals).run_pipeline(Path("input.wav"), None)
                assert totals == sorted(totals)
                assert totals[0] == 0
                assert {0.05, 0.75, 0.99, 1}.issubset(totals)
                assert totals.count(1) == 1

    async def test_inference_error_does_not_finish_the_tree(self) -> None:
        self.timestamps.side_effect = RuntimeError("VAD failed")
        totals: list[float] = []
        pipeline = self._pipeline(b"audio", totals)
        with pytest.raises(RuntimeError, match="VAD failed"):
            await pipeline.run_pipeline(Path("input.wav"), None)
        assert totals[-1] == pytest.approx(0.75 + 0.24 * 0.05)
        assert max(totals) < 1

    async def test_concurrent_runs_keep_independent_measurements(self) -> None:
        def transcribe(stream: BytesIO, **_: object) -> tuple[list[SimpleNamespace], SimpleNamespace]:
            end = int(stream.getvalue())
            word = SimpleNamespace(start=0, end=end, word="hello")
            return [SimpleNamespace(end=end, words=[word])], SimpleNamespace(duration=4)

        self.whisper.model.transcribe.side_effect = transcribe
        self.timestamps.return_value = [{"start": 0, "end": 1}]
        first: list[float] = []
        second: list[float] = []
        await asyncio.gather(
            self._pipeline(b"1", first).run_pipeline(Path("a.wav"), None),
            self._pipeline(b"3", second).run_pipeline(Path("b.wav"), None),
        )
        start, end = 0.05, 0.75
        assert [v for v in first if start < v < end] == pytest.approx([0.225])
        assert [v for v in second if start < v < end] == pytest.approx([0.575])
        assert first[-1] == second[-1] == 1
