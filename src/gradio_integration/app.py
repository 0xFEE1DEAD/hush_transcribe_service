"""Web adapter for the transcription pipeline."""

import asyncio
from collections.abc import AsyncIterator, Callable
from contextvars import copy_context
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

import gradio as gr

from shared.progress.reporter import HierarchicalProgressReporter
from speech_recognition.output.full_output_pipeline import FullOutputPipeline
from speech_recognition.pipeline.stages import DEFAULT_PIPELINE_STAGES

if TYPE_CHECKING:
    from shared.logging.interfaces import Logger
    from speech_recognition.output.interfaces import OutputService
    from speech_recognition.pipeline.pipeline import TranscriptionPipeline

type PipelineFactory = Callable[[OutputService, HierarchicalProgressReporter], TranscriptionPipeline]


def create_app(pipeline_factory: PipelineFactory, logger: Logger) -> gr.Blocks:
    """Build the UI without starting a server or loading models."""
    async def transcribe(
        source: str | None,
        speakers: str,
        progress: gr.Progress = gr.Progress(),  # noqa: B008 - injected by Gradio
    ) -> AsyncIterator[list[str]]:
        if not source:
            msg = "Загрузите аудио или видео."
            raise gr.Error(msg)
        if speakers not in choices:
            msg = "Выберите количество собеседников."
            raise gr.Error(msg)
        reporter = HierarchicalProgressReporter(DEFAULT_PIPELINE_STAGES, logger)
        loop = asyncio.get_running_loop()
        # Model workers lack the Gradio event ID needed to route progress to this request.
        request_context = copy_context()

        def update(value: float) -> None:
            loop.call_soon_threadsafe(progress, value, context=request_context)

        reporter.subscribe(update)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            csv = root / "transcribed.csv"
            txt = root / "transcribed.txt"
            plain = root / "transcribed-simple.txt"
            try:
                async with FullOutputPipeline(csv, txt, plain) as output:
                    pipeline = pipeline_factory(output, reporter)
                    await pipeline.run_pipeline(Path(source), None if speakers == "Авто" else int(speakers))
            except Exception as exc:
                logger.exception("Transcription failed", exc_info=exc)
                msg = "Ошибка обработки файла."
                raise gr.Error(msg) from exc
            # Gradio copies the files into its cache before resuming the generator.
            yield [str(csv), str(txt), str(plain)]

    choices = ["Авто", "2", "3", "4", "5"]
    with gr.Blocks(title="Hush", delete_cache=(3600, 3600)) as app:
        gr.Markdown("# Hush · Расшифровка речи")
        media = gr.File(label="Аудио или видео", type="filepath")
        count = gr.Radio(choices, value="Авто", label="Количество собеседников")
        start = gr.Button("Расшифровать", variant="primary")
        files = gr.File(label="Результаты", file_count="multiple", interactive=False)
        start.click(transcribe, inputs=[media, count], outputs=files)
    return app
