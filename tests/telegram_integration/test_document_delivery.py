"""The final progress message covers document delivery."""

import asyncio
from unittest.mock import AsyncMock, Mock, patch

import pytest

from telegram_integration.telegram_integration import TelegramBotApp


def test_failed_upload_never_announces_success() -> None:
    """Fail the last upload after the pipeline has already finished."""
    pipeline = AsyncMock()
    with patch("telegram_integration.telegram_integration.Bot", return_value=AsyncMock()):
        app = TelegramBotApp("token", Mock(return_value=pipeline), Mock())
    app.bot.get_file.return_value.file_path = "audio.wav"
    message = AsyncMock(text="2")
    message.answer_document.side_effect = [None, None, RuntimeError("upload failed")]
    state = AsyncMock()
    state.get_data.return_value = {"file_id": "audio"}
    handler = next(h.callback for h in app.router.message.handlers if h.callback.__name__ == "process_speakers_choice")
    with pytest.raises(RuntimeError, match="upload failed"):
        asyncio.run(handler(message, state))
    pipeline.run_pipeline.assert_awaited_once()
    edits = message.answer.return_value.edit_text.await_args_list
    assert "Ошибка" in edits[-1].args[0]
    assert all("Готово" not in edit.args[0] for edit in edits)
