import asyncio
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, Mock, patch

from gradio_integration.app import create_app
from speech_recognition.pipeline.stages import PipelineStage


class TestApp(IsolatedAsyncioTestCase):
    async def asyncSetUp(self) -> None:
        self.factory = Mock()
        self.factory.return_value.run_pipeline = AsyncMock()
        self.app = app = create_app(self.factory, logging.getLogger(__name__))
        await asyncio.to_thread(Path(app.GRADIO_CACHE).mkdir, parents=True, exist_ok=True)
        directory = self.enterContext(TemporaryDirectory(dir=app.GRADIO_CACHE))
        source = Path(directory) / "test-input.wav"
        source.touch()
        self.source = source
        self.args = [{"path": str(source), "meta": {"_type": "gradio.FileData"}}, "Авто"]

    async def test_worker_progress_reaches_request(self) -> None:
        async def run(_source: Path, _speakers: int | None) -> None:
            reporter = self.factory.call_args.args[1]
            await asyncio.get_running_loop().run_in_executor(None, reporter.report, 0.5, PipelineStage.TRANSCRIPTION)

        self.factory.return_value.run_pipeline.side_effect = run
        with patch("gradio.queueing.Queue.set_progress") as progress:
            result = await self.app.process_api(0, self.args, event_id="request-1")
            await self.app.process_api(0, self.args, iterator=result["iterator"], event_id="request-1")
        assert progress.call_args.args[0] == "request-1"

    async def test_downloads_survive_request_cleanup(self) -> None:
        app, factory, source = self.app, self.factory, self.source
        for choice, expected in [("Авто", None), ("3", 3)]:
            args = [{"path": str(source), "meta": {"_type": "gradio.FileData"}}, choice]
            result = await app.process_api(0, args)
            await app.process_api(0, args, iterator=result["iterator"])
            factory.return_value.run_pipeline.assert_awaited_with(source, expected)
            paths = [Path(file["path"]) for file in result["data"][0]]
            assert [path.name for path in paths] == ["transcribed.csv", "transcribed.txt", "transcribed-simple.txt"]
            assert all(path.is_file() for path in paths)
        assert factory.call_args_list[0].args[1] is not factory.call_args_list[1].args[1]
