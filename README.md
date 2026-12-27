# Hush - Transcription and speaker diarization from audio

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) to install the Python version pinned in `.python-version` (3.14.11). Python 3.15 is blocked by the lack of compatible `onnxruntime` wheels.

Needs to update submodules
```
git submodule update --init --recursive
```

For create virtual environment and install dependencies use command
```
uv sync
```
After downloading the model (see below), start the Gradio interface:
```bash
uv run src/main.py
```
Open the printed local URL (default http://127.0.0.1:7860), upload a media file and choose automatic speaker detection or 2–5 speakers. Download the result as CSV, speaker-labelled TXT or plain TXT. No API key is required.

Run tests with `ffmpeg` and `ffprobe` on `PATH`:
```bash
uv run pytest -rs
```
The speech fixture exercises real Silero VAD, Resemblyzer embeddings and clustering without a model download. The full CPU pipeline test also runs Whisper and checks the output CSV. It is skipped unless `models/medium/model.bin` exists. After downloading the model below, run both tests with:
```bash
uv run pytest -v tests/speech_recognition/pipeline/test_real_speech.py
```
run static analysis
```
uv run pyright
```

Download model
```bash
mkdir -p models/medium

for file in config.json model.bin tokenizer.json vocabulary.txt; do
    curl -fL --retry 5 -C - \
        "https://huggingface.co/Systran/faster-whisper-medium/resolve/main/$file" \
        -o "models/medium/$file"
done
```
