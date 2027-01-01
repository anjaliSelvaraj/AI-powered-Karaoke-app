# AI-powered Karaoke App

This application separates vocals from songs, transcribes the vocals into lyrics, and displays the results in a local web interface.

## Requirements

- Windows, macOS, or Linux
- Python 3.10 or newer (use a version supported by PyTorch and the packages in `src/requirements.txt`)
- FFmpeg installed and available on `PATH` for audio processing
- Several GB of free disk space for downloaded AI models and generated audio

Processing is resource-intensive. A CUDA-compatible NVIDIA GPU can speed it up; CPU-only processing is supported but slower.

## Install

From the repository root, create and activate a virtual environment, then install the dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r src\requirements.txt
```

If PowerShell blocks virtual-environment activation, see the [Python documentation](https://docs.python.org/3/library/venv.html) for alternatives. For GPU-enabled PyTorch, install the build that matches your CUDA setup using the [PyTorch installation selector](https://pytorch.org/get-started/locally/), then install the remaining requirements.

## Run the web app

With the virtual environment active, from the repository root run:

```powershell
python src\server.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). The web interface accepts MP3, WAV, and FLAC uploads and starts separation and transcription in the background. The Windows shortcut `start_server.bat` runs the same server.

## Process songs from disk

Put supported audio files (`.mp3`, `.wav`, `.m4a`, or `.flac`) in `resources\songs\`, then run:

```powershell
python src\main.py
```

On Windows, `start_full_pipeline.bat` runs this pipeline. `start_all.bat` starts the web server and then processes the songs in the same folder.

The app creates separated audio and transcriptions under `resources\final\htdemucs\<song-name>\`. The `resources/` directory is ignored by Git; keep your source songs and generated files locally.

## Optional OpenAI transcription

Local transcription is the default and does not require an API key. To configure the web server to use OpenAI Whisper, run:

```powershell
python setup_openai.py
```

This validates the key and writes it to the root `.env` file, which is ignored by Git and loaded when the web server starts. Restart the server after setup. Alternatively, set the variables in the same PowerShell session before starting the server:

```powershell
$env:OPENAI_API_KEY = "your-api-key"
$env:USE_OPENAI_API = "true"
python src\server.py
```

API usage may incur charges. The command-line batch pipeline uses local transcription.
