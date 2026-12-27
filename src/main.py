"""Assemble services and run the web app."""

import asyncio
import logging
from typing import TYPE_CHECKING

from gradio_integration.app import create_app
from infrastructure.execution.thread_task_executor import ThreadTaskExecutor
from speech_recognition.diarization.resemblyzer_with_silero_vad_diarization_service import (
    DiarizationModelProvider,
    ResemblyzerWithSileroVADDiarizationService,
)
from speech_recognition.interval_storage.intervaltree_storage_service import IntervalTreeStorageService
from speech_recognition.media.ffmpeg.ffmpeg_preparation_service import FfmpegPreparationService
from speech_recognition.pipeline.pipeline import TranscriptionPipeline
from speech_recognition.pipeline.stages import PipelineStage
from speech_recognition.transcription.faster_whisper_service import (
    FasterWhisperTranscriptionService,
    WhisperModelProvider,
)

if TYPE_CHECKING:
    from shared.progress.reporter import HierarchicalProgressReporter
    from speech_recognition.output.interfaces import OutputService


async def main() -> None:
    """Share workers and models, not request state."""
    logger = logging.Logger("hush_transcribe_service")  # noqa: LOG001 - keep the logger outside the global registry
    logger.addHandler(logging.StreamHandler())

    async with ThreadTaskExecutor() as transcription, ThreadTaskExecutor() as diarization:
        preparation = FfmpegPreparationService()
        whisper = WhisperModelProvider()
        speaker_models = DiarizationModelProvider()
        await asyncio.gather(
            transcription.execute(whisper.preload),
            diarization.execute(speaker_models.preload),
        )

        def create_pipeline(output: OutputService, reporter: HierarchicalProgressReporter) -> TranscriptionPipeline:
            return TranscriptionPipeline(
                preparation=preparation,
                diarization=ResemblyzerWithSileroVADDiarizationService(
                    diarization, speaker_models, reporter.child(PipelineStage.DIARIZATION),
                ),
                transcription=FasterWhisperTranscriptionService(
                    transcription, whisper, reporter.child(PipelineStage.TRANSCRIPTION),
                ),
                interval_storage=IntervalTreeStorageService(),
                output=output,
                reporter=reporter,
            )

        app = create_app(create_pipeline, logger)
        app.launch(prevent_thread_lock=True)
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.to_thread(app.close)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Сервис остановлен.")  # noqa: T201 - CLI shutdown confirmation
