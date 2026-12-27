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
run scripts use command
```
uv run <file>
```
run tests
```
uv run pytest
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
