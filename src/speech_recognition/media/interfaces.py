"""Contains interfaces for media module."""

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from contextlib import AbstractAsyncContextManager
    from pathlib import Path

    from aiofiles.threadpool.binary import AsyncBufferedReader


class MediaPreparationService(Protocol):
    """Interface for strategy preparing media for computing."""

    def get_prepared_file(self, filename: Path) -> AbstractAsyncContextManager[AsyncBufferedReader]:
        """Return path to prepared audio file."""
        ...
