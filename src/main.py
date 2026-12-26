"""Assemble services and run the Telegram bot."""

import asyncio

from infrastructure.execution.thread_task_executor import ThreadTaskExecutor
from settings.settings import Settings
from speech_recognition.diarization.resemblyzer_with_silero_vad_diarization_service import (
    ResemblyzerWithSileroVADDiarizationService,
)
from speech_recognition.media.ffmpeg.ffmpeg_preparation_service import FfmpegPreparationService
from speech_recognition.transcription.faster_whisper_service import FasterWhisperTranscriptionService
from telegram_integration.telegram_integration import TelegramBotApp


async def main() -> None:
    """Keep both inference workers alive for the lifetime of the bot."""
    settings = Settings()
    if settings.telegram_api_key is None:
        msg = "TELEGRAM API KEY NEEDED"
        raise RuntimeError(msg)

    async with ThreadTaskExecutor() as transcription, ThreadTaskExecutor() as diarization:
        app = TelegramBotApp(
            settings.telegram_api_key,
            preparation=FfmpegPreparationService(),
            diarization=ResemblyzerWithSileroVADDiarizationService(diarization),
            transcription=FasterWhisperTranscriptionService(transcription),
        )
        await app.run()


if __name__ == "__main__":
    asyncio.run(main())
