"""Media preparation tests without external processes."""

import asyncio
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch

import pytest

from speech_recognition.media.exceptions import MediaFileCanNotBeReadError, MediaFileNotFoundError, MediaUnknownError
from speech_recognition.media.ffmpeg import ffmpeg_preparation_service as media


class TestFfmpegPreparationService(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        self.source = Path(self.enterContext(TemporaryDirectory())) / "input.mp3"
        self.source.touch()
        self.service = media.FfmpegPreparationService()
        self.probe = self.enterContext(patch.object(media.ffmpeg, "probe"))
        source = self.enterContext(patch.object(media.ffmpeg, "input"))
        self.output = source.return_value.afftdn.return_value.loudnorm.return_value.output

    async def test_missing_input_skips_probe(self) -> None:
        await asyncio.to_thread(self.source.unlink)
        with pytest.raises(MediaFileNotFoundError):
            await self.enterAsyncContext(self.service.get_prepared_file(self.source))
        self.probe.assert_not_called()

    async def test_rejects_unreadable_input(self) -> None:
        self.probe.side_effect = ValueError("bad header")
        with pytest.raises(MediaFileCanNotBeReadError):
            await self.enterAsyncContext(self.service.get_prepared_file(self.source))
        self.output.assert_not_called()

    async def test_removes_prepared_file_after_use(self) -> None:
        async with self.service.get_prepared_file(self.source) as audio:
            name = audio.name
            assert isinstance(name, (str, Path))
            path = Path(name)
            data = await audio.read()
        assert data == b""
        assert audio.closed
        assert not await asyncio.to_thread(path.exists)
        assert await asyncio.to_thread(self.source.exists)

    async def test_preserves_consumer_error_and_cleans_up(self) -> None:
        error = TypeError("decoder failed")
        with pytest.raises(TypeError) as caught:
            async with self.service.get_prepared_file(self.source) as audio:
                raise error
        assert caught.value is error
        assert audio.closed
        assert not await asyncio.to_thread(self.output.call_args.kwargs["filename"].exists)

    async def test_cleans_up_failed_conversion(self) -> None:
        self.output.return_value.run.side_effect = OSError("disk full")
        with pytest.raises(MediaUnknownError):
            await self.enterAsyncContext(self.service.get_prepared_file(self.source))
        assert not await asyncio.to_thread(self.output.call_args.kwargs["filename"].exists)
