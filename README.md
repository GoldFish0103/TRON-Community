# TRON Community Edition

An early-stage, local-first personal assistant for Windows, written in Python. TRON combines a simple desktop chat with local model inference, optional speech input and user-approved persistent memory. This is a development preview, not a production-ready assistant.

## Features
- Local Ollama chat (default model: qwen2.5:3b).
- Text chat, deterministic local time/date commands and a Tkinter interface.
- Optional manual microphone input and one-request-per-wake hands-free mode.
- Vosk wake detection and optional local whisper.cpp transcription.
- Optional Windows spoken replies; text-only is the default.
- SQLite long-term memory, with confirmation and edit/delete controls in the interface.

## Getting started (Windows)
The development environment used Python 3.14.8. Install Python with Tkinter, and Ollama from its official distribution. From this directory in PowerShell:

    py -3.14 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    ollama pull qwen2.5:3b
    ollama serve

If Ollama is already running, do not start another server. In another terminal:

    .\.venv\Scripts\python.exe -m app.main

For the desktop UI (hands-free off at startup):

    .\.venv\Scripts\python.exe -m app.interfaces.chat_window

The text-only CLI does not require a microphone or speech models. The UI's text mode can also be used without starting microphone capture.

## Optional voice setup
Download the official small English Vosk model from https://alphacephei.com/vosk/models and unpack it inside this checkout at models/vosk-model-small-en-us-0.15. Keep model files local and out of Git.

For optional offline Whisper, use the official whisper.cpp Windows CPU release b5907 from https://github.com/ggml-org/whisper.cpp/releases and the multilingual base GGML model at https://huggingface.co/ggerganov/whisper.cpp. Place whisper-cli.exe and required runtime DLLs in asr_comparison/whisper-b5907-base/runtime/Release, and ggml-base.bin in the parent whisper-b5907-base folder. The adapter checks the model checksum and available RAM before loading. Start with:

    $env:TRON_ASR_ENGINE = "whisper"
    .\.venv\Scripts\python.exe -m app.interfaces.chat_window

Models and runtimes are separate third-party downloads under their own terms; they are not redistributed here. Voice recognition, especially names, quiet speech and mixed languages, remains experimental. Hands-free mode monitors locally for the wake phrase only when deliberately enabled; full request capture follows a wake phrase. Optional diagnostics may print transcripts to the console, so leave them disabled unless needed.

## Privacy
No personal memories, recordings, access tokens, local databases, backup folders, model weights or logs are included. By default, the community edition stores its own SQLite database outside the checkout under %LOCALAPPDATA%\TRON-Community (or the user's home directory fallback). TRON_DATA_DIR can select a different local data directory. The application sends model prompts to Ollama on localhost, not a cloud provider by default. Protect your local machine; this prototype is not a complete security or encryption solution.

## Testing
The following suite uses mock/synthetic inputs rather than recording a microphone or contacting a live model:

    .\.venv\Scripts\python.exe -B -m unittest discover -s tests -p "test_*.py"

Run from the repository root. Actual live recognition and playback require separately authorized manual testing.

## Current status
The project is an early prototype. Voice accuracy, latency, multilingual evaluation and reproducible setup require additional work. See CONTRIBUTING.md.

## License
TRON Community Edition source and documentation are available under the MIT License (see LICENSE). Separately installed third-party dependencies and models retain their own licenses. No third-party model binaries or voice samples are included.
