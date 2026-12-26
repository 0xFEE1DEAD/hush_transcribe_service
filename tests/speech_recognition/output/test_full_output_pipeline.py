"""Verify all output formats against real temporary files."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase

from speech_recognition.output.full_output_pipeline import FullOutputPipeline


class TestFullOutputPipeline(IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.csv = folder / "output.csv"
        self.txt = folder / "output.txt"
        self.simple = folder / "simple.txt"
        self.pipeline = FullOutputPipeline(self.csv, self.txt, self.simple)

    async def test_writes_escaped_csv_and_both_text_formats(self) -> None:
        sentence = 'Привет, "мир"!'
        async with self.pipeline as output:
            await output.output(0.0, 1.5, sentence, "A")
            await output.output(1.5, 2.0, " Hi", "B")
        with self.csv.open(encoding="utf-8", newline="") as stream:
            _, first, second = csv.reader(stream)
        assert first == ["0:00:00", "0:00:01.500000", "0.0", "1.5", "A", sentence]
        assert second == ["0:00:01.500000", "0:00:02", "1.5", "2.0", "B", " Hi"]
        assert self.txt.read_text(encoding="utf-8") == (
            f"A: [0:00:00 - 0:00:01.500000]\n\t{sentence}\nB: [0:00:01.500000 - 0:00:02]\n\t Hi\n"
        )
        assert self.simple.read_text(encoding="utf-8") == f"{sentence} Hi"

    async def test_empty_output_contains_only_csv_header(self) -> None:
        async with self.pipeline:
            pass
        with self.csv.open(encoding="utf-8", newline="") as stream:
            assert list(csv.reader(stream)) == [
                ["From (humanized)", "To (humanized)", "From (seconds)", "To (seconds)", "Speaker Title", "Sentence"],
            ]
        assert self.txt.read_bytes() == self.simple.read_bytes() == b""
