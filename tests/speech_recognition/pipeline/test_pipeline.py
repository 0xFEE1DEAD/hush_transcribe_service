"""Pipeline contract tests."""

from pathlib import Path
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, MagicMock, call

import pytest
from aiofiles.threadpool.binary import AsyncBufferedReader

from speech_recognition.diarization.interfaces import DiarizationService, SpeakerSegment
from speech_recognition.interval_storage.intervaltree_storage_service import IntervalTreeStorageService
from speech_recognition.media.interfaces import MediaPreparationService
from speech_recognition.output.interfaces import OutputService
from speech_recognition.pipeline.interfaces import ProgressObserver
from speech_recognition.pipeline.pipeline import TranscriptionPipeline
from speech_recognition.transcription.interfaces import SpeechWord, TranscriptionService


class TestTranscriptionPipeline(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.file = AsyncMock(spec=AsyncBufferedReader)
        preparation = MagicMock(spec=MediaPreparationService)
        self.context = preparation.get_prepared_file.return_value
        self.context.__aenter__.return_value = self.file
        self.transcription = MagicMock(spec=TranscriptionService)
        self.diarization = MagicMock(spec=DiarizationService)
        self.output = MagicMock(spec=OutputService)
        self.progress = MagicMock(spec=ProgressObserver)
        self.pipeline = TranscriptionPipeline(
            preparation,
            self.diarization,
            self.transcription,
            IntervalTreeStorageService(),
            self.output,
            self.progress,
        )

    async def test_groups_words_by_speaker_and_reports_progress(self) -> None:
        self.transcription.transcribe.return_value.__aiter__.return_value = [
            SpeechWord((0, 1), "Hello"),
            SpeechWord((1, 2), " there"),
            SpeechWord((2, 3), "Hi"),
        ]
        segments = self.diarization.get_segments_from_file
        segments.return_value.__aiter__.return_value = [
            SpeakerSegment(time=(0, 2), key="A"),
            SpeakerSegment(time=(2, 3), key="B"),
        ]
        await self.pipeline.run_pipeline(Path("input.wav"), 2)
        self.file.seek.assert_awaited_once_with(0)
        segments.assert_called_once_with(self.file, 2)
        assert self.output.output.await_args_list == [call(0, 2, "Hello there", "A"), call(2, 3, "Hi", "B")]
        assert self.progress.update.await_args_list == [call(0), call(5), call(50), call(100)]
        self.context.__aexit__.assert_awaited_once()

    async def test_failure_closes_input_and_skips_diarization(self) -> None:
        self.transcription.transcribe.side_effect = RuntimeError("inference failed")
        with pytest.raises(RuntimeError, match="inference failed"):
            await self.pipeline.run_pipeline(Path("input.wav"), None)
        self.context.__aexit__.assert_awaited_once()
        self.diarization.get_segments_from_file.assert_not_called()
        self.output.output.assert_not_awaited()
        assert self.progress.update.await_args_list == [call(0), call(5)]
