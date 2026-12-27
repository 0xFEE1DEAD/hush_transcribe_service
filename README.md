# Hush - Transcription and speaker diarization from audio

## Run with Docker Compose

Install Docker with Compose v2. From the repository root, [download the Whisper model](#download-the-model) **before building**. The CPU and NVIDIA images copy `models/medium/` into the image, so rebuild if you replace the model. The AMD container mounts this directory read-only at runtime. Python, uv and FFmpeg are included in the container.

CPU and AMD images use CPU-only PyTorch for diarization to avoid downloading NVIDIA libraries. AMD acceleration for transcription uses CTranslate2 with HIP, independently of PyTorch.

Choose one of the following commands:

**CPU**
```bash
docker compose -f infra/docker-compose.cpu.yaml up --build
```

**NVIDIA GPU** — requires a compatible NVIDIA driver and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) configured for Docker.
```bash
docker compose -f infra/docker-compose.gpu.yaml up --build
```

**AMD GPU (experimental, Linux)** — the host needs an AMD kernel driver exposing `/dev/kfd` and `/dev/dri` to Docker. The image builds CTranslate2 with HIP for the architectures listed in the bundled rocBLAS kernel library. No GPU is required during the build. Runtime compatibility depends on ROCm support for your GPU.

Run from the repository root. The first command creates `.env` only if it does not already exist:

```bash
cp -n .env.example .env
docker compose --env-file .env -f infra/docker-compose.amd.yaml up --build
```

The first build downloads the ROCm SDK. Compiling for multiple architectures takes more time and memory. To customize the build, set these optional variables in the root `.env` (ignored by Git) and rerun the command above:

- `AMDGPU_TARGET`: a single architecture reported by `rocminfo` for a faster build, or a semicolon-separated list of targets.
- `CMAKE_BUILD_PARALLEL_LEVEL`: number of parallel build jobs (default: 4). Reduce it if the build runs out of memory.
- `HSA_OVERRIDE_GFX_VERSION`: experimental runtime compatibility override. Leave unset for native support. If needed, use a compatible version and include the corresponding architecture in `AMDGPU_TARGET`. A mismatch can crash inference.

To check GPU visibility independently of the model:

```bash
docker compose --env-file .env -f infra/docker-compose.amd.yaml run --rm app python -c 'import ctranslate2 as ct; print(ct.get_cuda_device_count())'
```

CTranslate2 uses the same API name for HIP and CUDA. A positive count confirms detection, not successful inference.

Once the models finish loading, open http://127.0.0.1:7860 on the Docker host. By default, the interface is only accessible from that machine.

Press `Ctrl+C` to stop the service. To remove the stopped container and network, run the command matching your setup:

```bash
docker compose -f infra/docker-compose.cpu.yaml down  # CPU
docker compose -f infra/docker-compose.gpu.yaml down  # NVIDIA GPU
docker compose --env-file .env -f infra/docker-compose.amd.yaml down  # AMD GPU
```

## Run locally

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

## Download the model

```bash
mkdir -p models/medium

for file in config.json model.bin tokenizer.json vocabulary.txt; do
    curl -fL --retry 5 -C - \
        "https://huggingface.co/Systran/faster-whisper-medium/resolve/main/$file" \
        -o "models/medium/$file"
done
```
