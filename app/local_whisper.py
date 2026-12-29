"""Optional offline Whisper transcription, isolated from wake-word detection."""
import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import wave

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = ROOT / "asr_comparison" / "whisper-b5907-base"
EXE = RUNTIME / "runtime" / "Release" / "whisper-cli.exe"
MODEL = RUNTIME / "ggml-base.bin"
MODEL_SHA1 = "465707469ff3a37a2b9b8d8f89f2f99de7299dac"


def available_memory_bytes():
    """Read Windows available physical RAM without loading the model."""
    class MemoryStatus(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong) for name in
            ("total_phys", "avail_phys", "total_page", "avail_page",
             "total_virtual", "avail_virtual", "avail_extended")]
    status = MemoryStatus()
    status.length = ctypes.sizeof(status)
    if os.name != "nt" or not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
        raise RuntimeError("Unable to verify available memory.")
    return status.avail_phys


def ready():
    """Require a complete checksum-verified model and sufficient RAM."""
    if not EXE.is_file() or not MODEL.is_file():
        raise RuntimeError("Local Whisper comparison files are not installed.")
    with MODEL.open("rb") as model_file:
        if hashlib.file_digest(model_file, "sha1").hexdigest() != MODEL_SHA1:
            raise RuntimeError("Local Whisper model is incomplete or checksum verification failed.")
    if available_memory_bytes() < 1280 * 1024 * 1024:
        raise RuntimeError("Not enough available RAM for local Whisper; use Vosk for now.")


def transcribe(audio, *, language="auto", name_hint=False):
    """Transcribe PCM locally; discard the temporary audio after completion."""
    audio = np.asarray(audio, dtype=np.int16)
    if not audio.size:
        return ""
    ready()
    with tempfile.TemporaryDirectory(prefix="tron_voice_") as directory:
        path = Path(directory) / "speech.wav"
        with wave.open(str(path), "wb") as target:
            target.setnchannels(1)
            target.setsampwidth(2)
            target.setframerate(16000)
            target.writeframes(audio.astype("<i2", copy=False).tobytes())
        command = [str(EXE), "-m", str(MODEL), "-f", str(path), "-l", language,
                   "-t", "2", "-ng", "-nt", "-np", "-sns"]
        if name_hint:
            command.extend(["--prompt", "TRON"])
        result = subprocess.run(
            command,
            cwd=str(EXE.parent), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=90, check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return result.stdout.strip()
