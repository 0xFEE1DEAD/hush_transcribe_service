"""Russian presentation of transcription progress."""

from enum import StrEnum
from typing import ClassVar

from speech_recognition.diarization.stages import DiarizationStage
from speech_recognition.pipeline.stages import DEFAULT_PIPELINE_STAGES, PipelineStage


class Outcome(StrEnum):
    COMPLETED = "✅ Готово"
    FAILED = "❌ Ошибка обработки"
    CANCELLED = "⛔ Обработка отменена"


class TelegramProgressFormatter:
    _titles: ClassVar[dict[str, str]] = {
        PipelineStage.PREPARATION: "Подготовка аудио",
        PipelineStage.TRANSCRIPTION: "Распознавание речи",
        PipelineStage.DIARIZATION: "Определение спикеров",
        PipelineStage.OUTPUT: "Формирование результата",
        DiarizationStage.AUDIO_LOADING: "Загрузка аудио",
        DiarizationStage.VOICE_ACTIVITY_DETECTION: "Поиск участков речи",
        DiarizationStage.EMBEDDING_EXTRACTION: "Анализ голосов",
        DiarizationStage.CLUSTERING: "Группировка голосов",
    }

    def format(self, values: dict[str, float], total: float, outcome: Outcome | None = None) -> str:
        """Render pending, active and finished stages from local fractions."""
        percent = min(100 if outcome is Outcome.COMPLETED else 99, int(total * 100))
        filled = percent // 10
        bar = "█" * filled + "░" * (10 - filled)
        lines = [f"[{bar}] {percent}%", ""]
        for stage in DEFAULT_PIPELINE_STAGES:
            title = self._titles[stage.key]
            if stage.key not in values:
                lines.append(f"⏳ {title}")
            elif values[stage.key] == 1:
                lines.append(f"✅ {title}")
            else:
                icon = outcome[:1] if outcome else "🔄"
                lines.append(f"{icon} {title} — {int(values[stage.key] * 100)}%")
                lines.extend(
                    f"   {self._titles[child.key]} — {int(values[child.key] * 100)}%"
                    for child in stage.stages
                    if child.key in values and values[child.key] < 1
                )
        if outcome:
            lines.extend(("", outcome))
        return "\n".join(lines)
