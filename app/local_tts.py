"""Offline Windows text-to-speech. Audio output only, never microphone input."""
import base64
import subprocess
import time

SCRIPT = """
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$speaker = New-Object System.Speech.Synthesis.SpeechSynthesizer
try {
    $text = [Console]::In.ReadToEnd()
    if ($text.Trim()) { $speaker.Speak($text) }
} finally { $speaker.Dispose() }
"""


def speak_text(text, *, cancelled=lambda: False):
    """Use the system-selected local voice and support a stop request."""
    if not text.strip() or cancelled():
        return
    action = base64.b64encode(SCRIPT.encode("utf-16le")).decode("ascii")
    proc = subprocess.Popen(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", action],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    deadline = time.monotonic() + 120.0
    payload = text[:4000].encode("utf-8")
    try:
        while not cancelled() and time.monotonic() < deadline:
            try:
                proc.communicate(input=payload, timeout=0.25)
                if proc.returncode:
                    raise RuntimeError("Local speech output failed.")
                return
            except subprocess.TimeoutExpired:
                payload = None
        proc.terminate()
        proc.wait(timeout=3)
        if not cancelled():
            raise TimeoutError("Local speech output timed out.")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
