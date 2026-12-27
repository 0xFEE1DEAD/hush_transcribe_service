"""Run inference on two English sentences synthesized with eSpeak NG (en-us, 145 wpm)."""

import asyncio
import csv
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, skipUnless

from infrastructure.execution.thread_task_executor import ThreadTaskExecutor
from shared.progress.reporter import HierarchicalProgressReporter
from speech_recognition.diarization.resemblyzer_with_silero_vad_diarization_service import (
    DiarizationModelProvider,
    ResemblyzerWithSileroVADDiarizationService,
)
from speech_recognition.interval_storage.intervaltree_storage_service import IntervalTreeStorageService
from speech_recognition.media.ffmpeg.ffmpeg_preparation_service import FfmpegPreparationService
from speech_recognition.output.csv_file_output_service import CsvFileOutputService
from speech_recognition.pipeline.pipeline import TranscriptionPipeline
from speech_recognition.pipeline.stages import DEFAULT_PIPELINE_STAGES, PipelineStage
from speech_recognition.transcription.faster_whisper_service import (
    FasterWhisperTranscriptionService,
    WhisperModelProvider,
)

SPEECH = Path(__file__).with_name("speech.flac")


class TestRealSpeech(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.reporter = HierarchicalProgressReporter(DEFAULT_PIPELINE_STAGES, logging.getLogger(__name__))
        self.preparation = FfmpegPreparationService()
        worker = await self.enterAsyncContext(ThreadTaskExecutor())
        models = DiarizationModelProvider()
        await worker.execute(models.preload)
        self.diarization = ResemblyzerWithSileroVADDiarizationService(
            worker, models, self.reporter.child(PipelineStage.DIARIZATION),
        )

    async def test_speech_triggers_encoder_and_clustering(self) -> None:
        async with self.preparation.get_prepared_file(SPEECH) as audio:
            segments = [s async for s in self.diarization.get_segments_from_file(audio, 1)]
        assert len(segments) > 1
        assert {s.key for s in segments} == {"SPEAKER_0"}

    @skipUnless(Path("models/medium/model.bin").is_file(), "Local Whisper medium model required")
    async def test_pipeline_writes_recognized_speech_to_csv(self) -> None:
        destination = Path(self.enterContext(TemporaryDirectory())) / "result.csv"
        worker = await self.enterAsyncContext(ThreadTaskExecutor())
        whisper = WhisperModelProvider(device="cpu")
        await worker.execute(whisper.preload)
        transcription = FasterWhisperTranscriptionService(
            worker, whisper, self.reporter.child(PipelineStage.TRANSCRIPTION),
        )
        async with CsvFileOutputService(destination) as output:
            pipeline = TranscriptionPipeline(
                self.preparation, self.diarization, transcription, IntervalTreeStorageService(), output,
                reporter=self.reporter,
            )
            await pipeline.run_pipeline(SPEECH, n_speakers=1)

        result = await asyncio.to_thread(destination.read_text, encoding="utf-8")
        rows = list(csv.DictReader(result.splitlines()))
        assert {row["Speaker Title"] for row in rows} == {"SPEAKER_0"}
        text = " ".join(row["Sentence"] for row in rows).lower()
        assert "audio" in text
        assert "second" in text
