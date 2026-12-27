"""Entrypoint."""



from typing import TYPE_CHECKING

from .stages import PipelineStage

if TYPE_CHECKING:
    from pathlib import Path

    from shared.progress.interfaces import ProgressReporter
    from speech_recognition.diarization.interfaces import DiarizationService
    from speech_recognition.interval_storage.interfaces import IntervalStorageService
    from speech_recognition.media.interfaces import MediaPreparationService
    from speech_recognition.output.interfaces import OutputService
    from speech_recognition.transcription.interfaces import TranscriptionService


class TranscriptionPipeline:
    """Transcription pipeline with aggregated high level logic."""

    def __init__(  # noqa: PLR0913
        self,
        preparation: MediaPreparationService,
        diarization: DiarizationService,
        transcription: TranscriptionService,
        interval_storage: IntervalStorageService,
        output: OutputService,
        *,
        reporter: ProgressReporter,
    ) -> None:
        """Dependency injection."""
        self._preparation = preparation
        self._diarization = diarization
        self._transcription = transcription
        self._interval_storage = interval_storage
        self._output = output
        self._reporter = reporter

    async def run_pipeline(self, filename: Path, n_speakers: int | None) -> None:
        """Run audio computing."""
        self._reporter.report(0.0, PipelineStage.PREPARATION)
        async with self._preparation.get_prepared_file(filename) as file:
            self._reporter.report(1.0, PipelineStage.PREPARATION)
            async for word in self._transcription.transcribe(file):
                self._interval_storage.store(*word.time, word.word)

            await file.seek(0)
            stream = self._diarization.get_segments_from_file(file, n_speakers)
            segments = [segment async for segment in stream]

        self._reporter.report(0.0 if segments else 1.0, PipelineStage.OUTPUT)
        for index, segment in enumerate(segments, start=1):
            sentence = "".join(self._interval_storage.get(*segment.time))
            await self._output.output(*segment.time, sentence, segment.key)
            self._reporter.report(index / len(segments), PipelineStage.OUTPUT)
