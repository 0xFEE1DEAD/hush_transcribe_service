"""Relative costs within speaker diarization."""

from enum import StrEnum, auto

from shared.progress.models import Stage


class DiarizationStage(StrEnum):
    AUDIO_LOADING = auto()
    VOICE_ACTIVITY_DETECTION = auto()
    EMBEDDING_EXTRACTION = auto()
    CLUSTERING = auto()


DEFAULT_DIARIZATION_STAGES = (
    Stage(DiarizationStage.AUDIO_LOADING, 5),
    Stage(DiarizationStage.VOICE_ACTIVITY_DETECTION, 15),
    Stage(DiarizationStage.EMBEDDING_EXTRACTION, 75),
    Stage(DiarizationStage.CLUSTERING, 5),
)
