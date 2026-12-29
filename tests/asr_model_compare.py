r"""Opt-in, memory-gated, local-only Vosk model comparison.

Run from the project root with:
    .venv\Scripts\python.exe tests\asr_model_compare.py

The capture stays in memory and is sent through stdin to one child process at a
time. Neither audio nor comparison output is written to project files.
"""

import argparse
import ctypes
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
VOSK_RATE = 16000
DEFAULT_SECONDS = 6
DEFAULT_UTTERANCES = 3
DEFAULT_MIN_AVAILABLE_GIB = 18.0
MIN_DOCUMENTED_BIG_MODEL_GIB = 16.0
OS_HEADROOM_GIB = 2.0
MAX_RECORD_SECONDS = 20
MAX_WORKER_AUDIO_SECONDS = 30
WORKER_TIMEOUT_SECONDS = 180
MODEL_PATHS = (
    ("production-small", PROJECT_ROOT / "models" / "vosk-model-small-en-us-0.15"),
    ("candidate-0.22-lgraph", PROJECT_ROOT / "asr_comparison" / "vosk-model-en-us-0.22-lgraph"),
)


class _MemoryStatusEx(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


class _ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def get_memory_status():
    """Read Windows physical memory without importing or loading any model."""
    if os.name != "nt":
        raise RuntimeError("Windows memory status is unavailable on this platform.")
    status = _MemoryStatusEx()
    status.dwLength = ctypes.sizeof(status)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    global_memory_status = kernel32.GlobalMemoryStatusEx
    global_memory_status.argtypes = (ctypes.POINTER(_MemoryStatusEx),)
    global_memory_status.restype = ctypes.c_bool
    if not global_memory_status(ctypes.byref(status)):
        raise ctypes.WinError(ctypes.get_last_error())
    gib = 1024 ** 3
    return {
        "installed_gib": status.ullTotalPhys / gib,
        "available_gib": status.ullAvailPhys / gib,
        "memory_load_percent": int(status.dwMemoryLoad),
    }


def get_peak_working_set_bytes():
    """Return this process's Windows peak working set, or raise on failure."""
    if os.name != "nt":
        raise RuntimeError("Peak working-set measurement requires Windows.")
    counters = _ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    psapi = ctypes.WinDLL("psapi", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    get_process_memory_info = psapi.GetProcessMemoryInfo
    get_process_memory_info.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(_ProcessMemoryCounters),
        ctypes.c_ulong,
    )
    get_process_memory_info.restype = ctypes.c_bool
    if not get_process_memory_info(
        kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    return int(counters.PeakWorkingSetSize)


def check_memory_safety(memory_status, min_available_gib):
    """Fail closed unless Windows reports the configured physical-RAM margin."""
    try:
        threshold = float(min_available_gib)
    except (TypeError, ValueError):
        threshold = float("nan")
    if not math.isfinite(threshold):
        return {
            "safe": False,
            "reason": "minimum available-RAM threshold is not a finite number",
            "available_gib": None,
            "required_available_gib": None,
        }
    if threshold < MIN_DOCUMENTED_BIG_MODEL_GIB + OS_HEADROOM_GIB:
        return {
            "safe": False,
            "reason": (
                f"minimum threshold cannot be below "
                f"{MIN_DOCUMENTED_BIG_MODEL_GIB + OS_HEADROOM_GIB:.1f} GiB"
            ),
            "available_gib": None,
            "required_available_gib": threshold,
        }
    if not isinstance(memory_status, dict):
        return {
            "safe": False,
            "reason": "Windows physical-memory status could not be established",
            "available_gib": None,
            "required_available_gib": threshold,
        }
    try:
        available = float(memory_status["available_gib"])
        installed = float(memory_status["installed_gib"])
        load = int(memory_status["memory_load_percent"])
    except (KeyError, TypeError, ValueError):
        return {
            "safe": False,
            "reason": "Windows physical-memory status was incomplete or invalid",
            "available_gib": None,
            "required_available_gib": threshold,
        }
    if installed <= 0 or available < 0 or available > installed or not 0 <= load <= 100:
        return {
            "safe": False,
            "reason": "Windows physical-memory status was inconsistent",
            "installed_gib": installed,
            "available_gib": available,
            "memory_load_percent": load,
            "required_available_gib": threshold,
        }
    safe = available >= threshold
    return {
        "safe": safe,
        "reason": "available-memory margin is sufficient" if safe else "insufficient available physical RAM",
        "installed_gib": installed,
        "available_gib": available,
        "memory_load_percent": load,
        "required_available_gib": threshold,
        "basis": "Vosk big-model upper guidance plus configured OS headroom",
    }


def _json_result(raw_output):
    if isinstance(raw_output, str):
        raw_output = raw_output.encode("utf-8")
    return json.loads(raw_output.decode("utf-8"))


def run_model_child(model_label, model_path, pcm, min_available_gib,
                    process_runner=None, timeout=WORKER_TIMEOUT_SECONDS):
    """Run one model in an isolated child; subprocess.run reaps it before return."""
    process_runner = process_runner or subprocess.run
    command = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--model",
        str(model_path),
        "--min-available-gib",
        str(min_available_gib),
    ]
    try:
        completed = process_runner(
            command,
            input=pcm,
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "model": model_label,
            "error": f"worker timed out after {timeout} seconds and was stopped",
        }
    except Exception as exc:
        return {
            "ok": False,
            "model": model_label,
            "error": f"{type(exc).__name__}: {exc}",
        }

    try:
        result = _json_result(completed.stdout)
    except Exception:
        stderr = completed.stderr
        if isinstance(stderr, bytes):
            stderr = stderr.decode("utf-8", errors="replace")
        return {
            "ok": False,
            "model": model_label,
            "error": f"worker returned no valid result (exit {completed.returncode}): {str(stderr).strip()}",
        }
    result["model"] = model_label
    if completed.returncode != 0:
        result["ok"] = False
    return result


def run_worker(model_path, pcm, min_available_gib, memory_reader=None,
               model_loader=None, recognizer_factory=None,
               working_set_reader=None):
    """Child-side safety gate, model load, and unrestricted transcription."""
    memory_reader = memory_reader or get_memory_status
    try:
        status = memory_reader()
    except Exception as exc:
        status = None
        safety = check_memory_safety(status, min_available_gib)
        safety["reason"] = f"memory check failed: {type(exc).__name__}: {exc}"
        return {"ok": False, "safety": safety, "error": safety["reason"]}
    safety = check_memory_safety(status, min_available_gib)
    if not safety["safe"]:
        return {"ok": False, "safety": safety, "error": safety["reason"]}
    if not pcm or len(pcm) % 2 or len(pcm) > MAX_WORKER_AUDIO_SECONDS * VOSK_RATE * 2:
        return {
            "ok": False,
            "safety": safety,
            "error": "input must be non-empty mono int16 PCM of at most 30 seconds",
        }

    if model_loader is None or recognizer_factory is None:
        from vosk import KaldiRecognizer, Model

        model_loader = model_loader or Model
        recognizer_factory = recognizer_factory or KaldiRecognizer

    model_load_wall_start = time.perf_counter()
    model_load_cpu_start = time.process_time()
    model = model_loader(str(model_path))
    model_load_cpu = time.process_time() - model_load_cpu_start
    model_load_wall = time.perf_counter() - model_load_wall_start

    recognizer_init_wall_start = time.perf_counter()
    recognizer = recognizer_factory(model, VOSK_RATE)
    recognizer_init_wall = time.perf_counter() - recognizer_init_wall_start
    if hasattr(recognizer, "SetWords"):
        recognizer.SetWords(True)

    recognition_wall_start = time.perf_counter()
    recognition_cpu_start = time.process_time()
    chunk_bytes = 4000
    for start in range(0, len(pcm), chunk_bytes):
        recognizer.AcceptWaveform(bytes(pcm[start:start + chunk_bytes]))
    recognized = json.loads(recognizer.FinalResult())
    recognition_cpu = time.process_time() - recognition_cpu_start
    recognition_wall = time.perf_counter() - recognition_wall_start

    try:
        peak_working_set = working_set_reader or get_peak_working_set_bytes
        peak_working_set_bytes = peak_working_set()
    except Exception as exc:
        peak_working_set_bytes = None
        working_set_error = f"{type(exc).__name__}: {exc}"
    else:
        working_set_error = None

    samples = len(pcm) // 2
    return {
        "ok": True,
        "safety": safety,
        "input_rate_hz": VOSK_RATE,
        "channels": 1,
        "pcm_format": "mono_int16",
        "sample_count": samples,
        "duration_seconds": samples / VOSK_RATE,
        "model_load_seconds": model_load_wall,
        "model_load_cpu_seconds": model_load_cpu,
        "recognizer_init_seconds": recognizer_init_wall,
        "recognition_latency_seconds": recognition_wall,
        "recognition_cpu_seconds": recognition_cpu,
        "peak_working_set_bytes": peak_working_set_bytes,
        "peak_working_set_mib": (
            peak_working_set_bytes / (1024 ** 2)
            if peak_working_set_bytes is not None else None
        ),
        "working_set_measurement_error": working_set_error,
        "raw_transcript": recognized.get("text", "").strip(),
        "word_timings": recognized.get("result"),
        "recognizer": "unrestricted",
    }


def capture_audio(seconds, emit=print):
    """Capture only when called, using TRON's device and conversion policy."""
    sys.path.insert(0, str(PROJECT_ROOT))
    import numpy as np
    import sounddevice as sd
    from app.audio_input import (
        VOSK_RATE,
        _capture_formats,
        _devices_and_host_apis,
        compatible_input_devices,
        to_vosk_audio,
    )

    devices, host_apis = _devices_and_host_apis()
    candidates = compatible_input_devices(
        devices, host_apis, sd.default.device[0]
    )
    if not candidates:
        raise RuntimeError("No compatible microphone input devices were found.")

    failures = []
    for device_index, device in candidates:
        device_name = str(device.get("name", f"Device {device_index}"))
        for sample_rate, channels in _capture_formats(device):
            raw_audio = None
            try:
                sd.check_input_settings(
                    device=device_index,
                    samplerate=sample_rate,
                    channels=channels,
                    dtype="int16",
                )
                emit(
                    f"Opening {device_name} at {sample_rate} Hz, "
                    f"{channels} channel(s)..."
                )
                raw_audio = sd.rec(
                    int(seconds * sample_rate),
                    samplerate=sample_rate,
                    channels=channels,
                    dtype="int16",
                    device=device_index,
                )
                emit(
                    f"Recording has started for {seconds} seconds. "
                    "Speak a natural phrase now."
                )
                sd.wait()
                normalized = to_vosk_audio(raw_audio, sample_rate, channels)
                emit(
                    f"Selected microphone: {device_name} (device {device_index}); "
                    f"normalized to mono {VOSK_RATE} Hz int16."
                )
                return normalized
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                failure = (
                    f"{device_name} at {sample_rate} Hz/{channels} ch: "
                    f"{type(exc).__name__}: {exc}"
                )
                failures.append(failure)
                emit(f"Microphone unavailable ({failure})")
            finally:
                try:
                    sd.stop()
                except Exception as exc:
                    emit(f"Audio cleanup warning: {type(exc).__name__}: {exc}")
                if raw_audio is not None and hasattr(raw_audio, "fill"):
                    raw_audio.fill(0)

    raise RuntimeError(
        "Could not record from any compatible microphone. "
        + "; ".join(failures[-5:])
    )


def _print_safety(label, safety, emit):
    installed = safety.get("installed_gib", "unknown")
    load = safety.get("memory_load_percent", "unknown")
    emit(
        f"{label}: {'PASS' if safety.get('safe') else 'ABORT'} - "
        f"{safety.get('reason')} (available={safety.get('available_gib')} GiB, "
        f"installed={installed} GiB, load={load}%, "
        f"required={safety.get('required_available_gib')} GiB)"
    )


def run_harness(utterance_count=DEFAULT_UTTERANCES, seconds=DEFAULT_SECONDS,
                min_available_gib=DEFAULT_MIN_AVAILABLE_GIB,
                memory_reader=None, audio_recorder=None, process_runner=None,
                input_fn=None, emit=None, stop_audio=None,
                model_paths=MODEL_PATHS):
    """Interactive harness, injectable for deterministic unit tests."""
    memory_reader = memory_reader or get_memory_status
    input_fn = input_fn or input
    emit = emit or print
    process_runner = process_runner or subprocess.run
    if min_available_gib < MIN_DOCUMENTED_BIG_MODEL_GIB + OS_HEADROOM_GIB:
        emit(
            f"Safety threshold must be at least "
            f"{MIN_DOCUMENTED_BIG_MODEL_GIB + OS_HEADROOM_GIB:.1f} GiB available."
        )
        return 2
    if not 1 <= seconds <= MAX_RECORD_SECONDS:
        emit(f"Recording duration must be from 1 to {MAX_RECORD_SECONDS} seconds.")
        return 2
    if utterance_count < 1:
        emit("At least one utterance is required.")
        return 2
    for _label, model_path in model_paths:
        if not Path(model_path).is_dir():
            emit(f"Model folder not found: {model_path}")
            return 2

    try:
        status = memory_reader()
    except Exception as exc:
        _print_safety(
            "Preflight memory check",
            check_memory_safety(None, min_available_gib) | {
                "reason": f"memory check failed: {type(exc).__name__}: {exc}"
            },
            emit,
        )
        return 2
    safety = check_memory_safety(status, min_available_gib)
    _print_safety("Preflight memory check", safety, emit)
    if not safety["safe"]:
        return 2

    emit(
        "No model has been loaded. Audio will be captured only after you type "
        "CAPTURE. Each sample stays in memory and is sent only to local child processes."
    )
    emit(
        "Safety note: Vosk does not publish an exact peak-RAM figure for this "
        "lgraph model; the gate uses its general big-model ceiling plus 2 GiB headroom."
    )
    try:
        if input_fn("Type CAPTURE to begin, or anything else to cancel: ").strip() != "CAPTURE":
            emit("Cancelled before microphone capture; no model was loaded.")
            return 0
    except (EOFError, KeyboardInterrupt):
        emit("Cancelled before microphone capture; no model was loaded.")
        return 0

    if audio_recorder is None:
        audio_recorder = lambda seconds: capture_audio(seconds, emit=emit)
    if stop_audio is None:
        try:
            import sounddevice
        except Exception:
            sounddevice = None
        stop_audio = getattr(sounddevice, "stop", lambda: None)

    for index in range(utterance_count):
        if index:
            try:
                if input_fn(
                    f"Press Enter to record sample {index + 1}, or type q to finish: "
                ).strip().casefold() == "q":
                    break
            except (EOFError, KeyboardInterrupt):
                emit("Capture stopped by user.")
                break
        audio = None
        pcm = bytearray()
        try:
            emit(
                f"Recording sample {index + 1}/{utterance_count} for {seconds} seconds. "
                "Speak a natural phrase after recording starts; no expected phrase is supplied to ASR."
            )
            audio = audio_recorder(seconds=seconds)
            if getattr(audio, "ndim", 1) != 1 or getattr(audio, "dtype", None) is None:
                raise RuntimeError("capture must return mono 16 kHz int16 samples")
            if str(audio.dtype) != "int16":
                raise RuntimeError("capture must return int16 samples")
            pcm.extend(audio.tobytes())
            if not pcm or len(pcm) % 2:
                raise RuntimeError("capture returned empty or invalid int16 PCM")
            emit(
                f"Captured {len(pcm) // 2} samples ({len(pcm) / 2 / VOSK_RATE:.2f} seconds) "
                "as mono 16 kHz int16 PCM; audio remains in memory."
            )

            for label, model_path in model_paths:
                result = run_model_child(
                    label,
                    model_path,
                    bytes(pcm),
                    min_available_gib,
                    process_runner=process_runner,
                )
                emit(json.dumps(result, ensure_ascii=False, default=str))
                if not result.get("ok"):
                    emit("Comparison stopped after a worker or safety failure.")
                    return 2
        except KeyboardInterrupt:
            emit("Interrupted; stopping local audio and clearing this sample.")
            return 130
        except Exception as exc:
            emit(f"Comparison failed: {type(exc).__name__}: {exc}")
            return 2
        finally:
            if pcm:
                pcm[:] = b"\x00" * len(pcm)
            if audio is not None and hasattr(audio, "fill"):
                audio.fill(0)
            try:
                stop_audio()
            except Exception as exc:
                emit(f"Audio cleanup warning: {type(exc).__name__}: {exc}")
            del audio
            del pcm

    emit("Comparison finished. Audio was not saved or sent online.")
    return 0


def _read_worker_stdin():
    maximum = MAX_WORKER_AUDIO_SECONDS * VOSK_RATE * 2
    pcm = bytearray(sys.stdin.buffer.read(maximum + 1))
    if len(pcm) > maximum:
        raise ValueError("PCM input exceeds the 30-second worker limit")
    return pcm


def _run_worker_cli(arguments):
    try:
        pcm = _read_worker_stdin()
        result = run_worker(
            arguments.model,
            pcm,
            arguments.min_available_gib,
        )
        print(json.dumps(result, ensure_ascii=False, default=str), flush=True)
        return 0 if result.get("ok") else 2
    except Exception as exc:
        print(json.dumps({
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }), flush=True)
        return 1
    finally:
        if "pcm" in locals() and isinstance(pcm, bytearray):
            pcm[:] = b"\x00" * len(pcm)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--utterances", type=int, default=DEFAULT_UTTERANCES)
    parser.add_argument("--seconds", type=int, default=DEFAULT_SECONDS)
    parser.add_argument(
        "--min-available-gib",
        type=float,
        default=DEFAULT_MIN_AVAILABLE_GIB,
        help=(
            "required free physical RAM (default 18 GiB; values below 18 GiB "
            "are rejected: Vosk documents up to 16 GiB for big models plus 2 GiB headroom)"
        ),
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--model", help=argparse.SUPPRESS)
    arguments = parser.parse_args(argv)
    if arguments.worker:
        if not arguments.model:
            print(json.dumps({"ok": False, "error": "worker model path is required"}))
            return 2
        return _run_worker_cli(arguments)
    return run_harness(
        utterance_count=arguments.utterances,
        seconds=arguments.seconds,
        min_available_gib=arguments.min_available_gib,
    )


if __name__ == "__main__":
    raise SystemExit(main())
