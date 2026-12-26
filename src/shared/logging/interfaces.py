"""Logging contract for application components."""

from typing import Protocol


class Logger(Protocol):
    def warning(self, message: str, /, *, exc_info: BaseException | None = None) -> None:
        """Log a recoverable problem with an optional exception and traceback."""
        ...

    def exception(self, message: str, /, *, exc_info: BaseException) -> None:
        """Log the supplied exception and its traceback."""
        ...
