# Windows Startup Guide

See [README.md](README.md) for installation requirements and detailed setup.

From the repository root, install dependencies once in a virtual environment:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r src\requirements.txt
```

Then choose how to run the app:

- **Web app only:** run `start_server.bat`, or run `python src\server.py` from the repository root. Open http://127.0.0.1:5000.
- **Process local songs:** place audio files in `resources\songs\` and run `start_full_pipeline.bat`, or run `python src\main.py`.
- **Web app and processing:** run `start_all.bat`. It starts the web server and processes files in `resources\songs\`.

Processing downloads AI models on first use and can take a long time. Results are written to `resources\final\`; Git ignores the entire `resources/` directory.
