"""Ffmpeg implementation."""

import asyncio
import tempfile
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import aiofiles
import ffmpeg

from speech_recognition.media.exceptions import MediaFileCanNotBeReadError, MediaFileNotFoundError, MediaUnknownError
from speech_recognition.media.interfaces import MediaPreparationService

from .exceptions import MediaFfmpegError


class FfmpegPreparationService(MediaPreparationService):
    """Implementation preparing strategy. Using ffmpeg for preparing."""

    @asynccontextmanager
    async def get_prepared_file(self, filename: Path):  # noqa: ANN201
        """Return path to prepared audio file."""
        if not await asyncio.to_thread(filename.exists):
            msg = f"File: ({filename}) not found"
            raise MediaFileNotFoundError(msg)

        try:
            await asyncio.to_thread(ffmpeg.probe, filename)
        except Exception as e:
            raise MediaFileCanNotBeReadError from e

        async with AsyncExitStack() as stack:
            try:
                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmpfile:
                    tempfile_path = Path(tmpfile.name)
                    stack.push_async_callback(asyncio.to_thread, tempfile_path.unlink, missing_ok=True)

                await asyncio.to_thread(self.__run_ffmpeg_pipeline, filename, tempfile_path)
                opened_file = await stack.enter_async_context(aiofiles.open(tempfile_path, "rb"))
            except ffmpeg.exceptions.FFMpegError as e:
                msg = "Ffmpeg runtime error"
                raise MediaFfmpegError(msg) from e
            except Exception as e:
                raise MediaUnknownError from e

            yield opened_file

    def __run_ffmpeg_pipeline(self, filename: Path, tempfile_path: Path) -> None:
        (
            ffmpeg.input(filename)
            .afftdn()
            .loudnorm(I=-16, LRA=5, TP=0)
            .output(filename=tempfile_path)
            .run(
                quiet=True,
                overwrite_output=True,
            )
        )
