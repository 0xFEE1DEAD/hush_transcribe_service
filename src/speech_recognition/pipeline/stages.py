"""Ordered stages and relative weights for a transcription request."""

from enum import StrEnum, auto

from shared.progress.models import Stage
from speech_recognition.diarization.stages import DEFAULT_DIARIZATION_STAGES


class PipelineStage(StrEnum):
    PREPARATION = auto()
    TRANSCRIPTION = auto()
    DIARIZATION = auto()
    OUTPUT = auto()


DEFAULT_PIPELINE_STAGES = (
    Stage(PipelineStage.PREPARATION, 5),
    Stage(PipelineStage.TRANSCRIPTION, 70),
    Stage(PipelineStage.DIARIZATION, 24, DEFAULT_DIARIZATION_STAGES),
    Stage(PipelineStage.OUTPUT, 1),
)
