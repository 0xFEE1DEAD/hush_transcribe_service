"""Exercise the real FFmpeg → faster-whisper → PyAV boundary without model downloads."""

import asyncio
import io
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

from faster_whisper.audio import decode_audio

from speech_recognition.media.ffmpeg.ffmpeg_preparation_service import FfmpegPreparationService


class TestWhisperDecoding(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.source = Path(self.enterContext(TemporaryDirectory())) / "silence.wav"
        rate = 8000
        with wave.open(str(self.source), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(rate)
            audio.writeframes(bytes(rate * 2))

    async def test_decodes_prepared_audio_at_whisper_sample_rate(self) -> None:
        async with FfmpegPreparationService().get_prepared_file(self.source) as audio:
            samples = await asyncio.to_thread(decode_audio, io.BytesIO(await audio.read()))
        assert samples.shape == (16_000,)
