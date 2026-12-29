"""Local microphone discovery and capture shared by TRON's voice entry points."""

from math import gcd
from collections import deque

import numpy as np
import sounddevice as sd
from scipy.signal import resample_poly, stft, istft

VOSK_RATE = 16000
VOICE_ACTIVITY_THRESHOLD = 250


def _devices_and_host_apis():
    devices = sd.query_devices()
    host_apis = sd.query_hostapis()
    return devices, host_apis


def compatible_input_devices(devices, host_apis, default_device=None):
    """Return input-capable devices, with the default input first."""
    if default_device is None:
        default_device = sd.default.device[0]

    usable = []
    for index, device in enumerate(devices):
        if int(device.get("max_input_channels", 0)) < 1:
            continue
        host_index = int(device.get("hostapi", -1))
        host_name = ""
        if 0 <= host_index < len(host_apis):
            host_name = str(host_apis[host_index].get("name", ""))
        name = str(device.get("name", ""))
        if "WDM-KS" in host_name.upper() or "WDM-KS" in name.upper():
            continue
        usable.append((index, device))

    usable.sort(key=lambda pair: pair[0] != default_device)
    return usable


def preferred_input_devices(devices, host_apis, default_device):
    """Prefer the same default microphone through native Windows WASAPI."""
    candidates = compatible_input_devices(devices, host_apis, default_device)
    candidates = [(i,d) for i,d in candidates
                  if not any(word in str(d.get("name","")).casefold()
                             for word in ("stereo mix","loopback","what u hear"))]
    default_name = (str(devices[default_device].get("name","")).rstrip(")").casefold()
                    if 0 <= default_device < len(devices) else "")
    def order(pair):
        index, device = pair
        name = str(device.get("name", "")).rstrip(")").casefold()
        host_index = int(device.get("hostapi",-1))
        host = str(host_apis[host_index].get("name","")) if 0 <= host_index < len(host_apis) else ""
        same = bool(default_name) and (name.startswith(default_name) or default_name.startswith(name))
        return 0 if same and "WASAPI" in host else 1 if index == default_device else 2
    return sorted(candidates,key=order)


def preferred_capture_formats(device, host_apis):
    formats = _capture_formats(device)
    host_index = int(device.get("hostapi",-1))
    host = str(host_apis[host_index].get("name","")) if 0 <= host_index < len(host_apis) else ""
    if "WASAPI" in host:
        rate = int(round(float(device.get("default_samplerate", VOSK_RATE))))
        channels = min(2, int(device.get("max_input_channels", 1)))
        formats.sort(key=lambda fmt: (fmt[0] != rate, fmt[1] != channels))
    return formats


def _capture_formats(device):
    max_channels = int(device.get("max_input_channels", 1))
    default_rate = int(round(float(device.get("default_samplerate", VOSK_RATE))))
    # Prefer Vosk's native rate when the device supports it. This avoids
    # repeatedly resampling each streaming frame; the device and channel
    # fallback ordering still applies when 16 kHz cannot be opened.
    rates = list(dict.fromkeys((VOSK_RATE, default_rate, 44100, 48000, 22050, 32000)))
    channels = list(range(1, min(max_channels, 2) + 1))
    # Mono is preferred, while stereo is useful when a device only supports it.
    return [(rate, channel_count) for rate in rates for channel_count in channels]


def to_vosk_audio(indata, sample_rate, channels):
    """Convert one int16 input frame to mono 16 kHz int16 samples."""
    if isinstance(indata, (bytes, bytearray, memoryview)):
        audio = np.frombuffer(indata, dtype=np.int16).reshape(-1, channels)
    else:
        audio = np.asarray(indata, dtype=np.int16)
        if audio.ndim == 1:
            audio = audio.reshape(-1, channels)
    if channels > 1:
        audio = audio.astype(np.int32).mean(axis=1).astype(np.int16)
    else:
        audio = audio[:, 0]
    if sample_rate != VOSK_RATE:
        divisor = gcd(sample_rate, VOSK_RATE)
        audio = resample_poly(
            audio, VOSK_RATE // divisor, sample_rate // divisor
        ).astype(np.int16)
    return np.asarray(audio, dtype=np.int16)


def voice_activity_level(audio):
    """Return a simple local RMS level for utterance buffering and timeout."""
    if not len(audio):
        return 0.0
    samples = np.asarray(audio, dtype=np.float32)
    return float(np.sqrt(np.mean(samples * samples)))


def record_vosk_audio(seconds=6):
    """Record from the first working input and return mono 16 kHz int16 audio."""
    devices, host_apis = _devices_and_host_apis()
    default_device = sd.default.device[0]
    candidates = compatible_input_devices(devices, host_apis, default_device)
    if not candidates:
        raise RuntimeError("No compatible microphone input devices were found.")

    failures = []
    for device_index, device in candidates:
        device_name = str(device.get("name", f"Device {device_index}"))
        for sample_rate, channels in _capture_formats(device):
            try:
                sd.check_input_settings(device=device_index, samplerate=sample_rate,
                                        channels=channels, dtype="int16")
                audio = sd.rec(int(seconds * sample_rate), samplerate=sample_rate,
                               channels=channels, dtype="int16", device=device_index)
                sd.wait()
                print(f"Selected microphone: {device_name} (device {device_index}, "
                      f"{sample_rate} Hz, {channels} channel(s))")
                audio = np.asarray(audio, dtype=np.int16)
                if audio.ndim == 2:
                    audio = audio.astype(np.int32).mean(axis=1).astype(np.int16)
                divisor = gcd(sample_rate, VOSK_RATE)
                if sample_rate != VOSK_RATE:
                    audio = resample_poly(audio, VOSK_RATE // divisor,
                                          sample_rate // divisor)
                return np.asarray(audio, dtype=np.int16)
            except Exception as exc:
                failures.append(f"{device_name} at {sample_rate} Hz/{channels} ch: {exc}")
                print(f"Microphone unavailable ({failures[-1]})")

    detail = "; ".join(failures[-5:])
    raise RuntimeError(f"Could not record from any compatible microphone. {detail}")

def noise_profile(audio):
    """Estimate steady background noise using the quiet calibration samples."""
    _, _, spectrum = stft(np.asarray(audio, dtype=np.float32), fs=VOSK_RATE,
                           nperseg=256, noverlap=128, boundary=None, padded=False)
    return np.percentile(np.abs(spectrum) ** 2, 65, axis=1)


def suppress_steady_noise(audio, profile):
    """Conservative local spectral noise suppression; preserve speech peaks."""
    samples = np.asarray(audio, dtype=np.float32)
    if len(samples) < 256 or not np.any(profile):
        return np.asarray(audio, dtype=np.int16)
    _, _, spectrum = stft(samples, fs=VOSK_RATE, nperseg=256, noverlap=128)
    power = np.abs(spectrum) ** 2
    gain = np.sqrt(np.clip(1.0 - 1.6 * profile[:, None] / (power + 1e-9),
                           0.25, 1.0))
    _, cleaned = istft(spectrum * gain, fs=VOSK_RATE,
                       nperseg=256, noverlap=128)
    return np.clip(cleaned[:len(samples)], -32768, 32767).astype(np.int16)


def speech_detector():
    """WebRTC classifies 20 ms speech frames locally, rather than volume alone."""
    import webrtcvad
    vad = webrtcvad.Vad(2)
    def detected(audio):
        audio = np.asarray(audio, dtype="<i2")
        votes = [vad.is_speech(audio[i:i+320].tobytes(), VOSK_RATE)
                 for i in range(0, len(audio)-319, 320)]
        return len(votes) >= 2 and sum(votes) >= 2
    return detected


def capture_utterance(read_frame, *, frame_seconds=0.1, start_timeout=5.0,
                      silence_timeout=1.5, max_seconds=20.0,
                      threshold=VOICE_ACTIVITY_THRESHOLD, end_threshold=None, cancelled=lambda: False,
                      activity_level=voice_activity_level, detector=None,
                      min_voice_frames=1, min_record_seconds=0.0):
    """Gather one bounded utterance from mono 16 kHz PCM frames."""
    pre_roll = deque(maxlen=max(1, round(0.4 / frame_seconds)))
    chunks = []
    quiet_frames = 0
    heard = False
    voiced_frames = 0
    for index in range(round(max_seconds / frame_seconds)):
        if cancelled():
            return np.empty(0, dtype=np.int16)
        frame = np.asarray(read_frame(), dtype=np.int16).copy()
        if cancelled():
            return np.empty(0, dtype=np.int16)
        active = activity_level(frame) >= (
            threshold if not heard or end_threshold is None else end_threshold
        )
        if detector is not None:
            active = detector(frame) and active
        if active:
            voiced_frames += 1
        if not heard:
            pre_roll.append(frame)
            if active:
                heard = True
                chunks.extend(pre_roll)
            elif index + 1 >= round(start_timeout / frame_seconds):
                break
        else:
            chunks.append(frame)
            quiet_frames = 0 if active else quiet_frames + 1
            if (quiet_frames >= round(silence_timeout / frame_seconds)
                    and index + 1 >= round(min_record_seconds / frame_seconds)):
                break
    if not heard or voiced_frames < min_voice_frames or cancelled():
        return np.empty(0, dtype=np.int16)
    return np.concatenate(chunks)


def record_voice_message(*, cancelled=lambda: False, on_ready=lambda: None,
                         on_calibrating=lambda name: None, start_timeout=5.0):
    """Capture one utterance locally; release the input before transcription."""
    devices, host_apis = _devices_and_host_apis()
    candidates = preferred_input_devices(devices, host_apis, sd.default.device[0])
    failures = []
    for device_index, device in candidates:
        name = str(device.get("name", ""))
        if any(word in name.casefold() for word in ("stereo mix", "loopback", "what u hear")):
            continue
        formats = preferred_capture_formats(device, host_apis)
        for sample_rate, channels in formats:
            if cancelled():
                return np.empty(0, dtype=np.int16)
            try:
                sd.check_input_settings(device=device_index, samplerate=sample_rate,
                                        channels=channels, dtype="int16")
                stream = sd.RawInputStream(device=device_index, samplerate=sample_rate,
                                           channels=channels, dtype="int16",
                                           blocksize=round(sample_rate / 10))
                try:
                    stream.start()
                except Exception:
                    stream.close()
                    raise
            except Exception as exc:
                failures.append(f"{name}: {exc}")
                continue
            try:
                on_calibrating(name)
                original_frames = []
                def read_native():
                    data, overflowed = stream.read(round(sample_rate / 10))
                    if overflowed:
                        raise RuntimeError("Microphone audio overflow; please try again.")
                    return bytes(data)
                def read_for_detection():
                    raw = read_native()
                    original_frames.append(raw)
                    return to_vosk_audio(raw, sample_rate, channels)
                # Brief quiet calibration, then keep all raw speech-path frames.
                ambient = []
                for _ in range(6):
                    if cancelled():
                        return np.empty(0, dtype=np.int16)
                    ambient.append(to_vosk_audio(read_native(), sample_rate, channels))
                noise = float(np.median([voice_activity_level(frame) for frame in ambient]))
                start_level = max(40.0, noise * 1.15 + 10.0)
                end_level = max(25.0, noise * 1.05 + 5.0)
                detector = speech_detector()
                on_ready()
                utterance = capture_utterance(read_for_detection, threshold=start_level,
                                              end_threshold=end_level,
                                              silence_timeout=1.6,
                                              min_record_seconds=5.0,
                                              start_timeout=start_timeout,
                                              cancelled=cancelled,
                                              detector=detector, min_voice_frames=3)
                if cancelled() or not len(utterance):
                    return np.empty(0, dtype=np.int16)
                # The actual recognizer gets one continuous native recording,
                # not separately resampled chunks or clipped pre-roll.
                return to_vosk_audio(b"".join(original_frames), sample_rate, channels)
            finally:
                stream.close()
    raise RuntimeError("Could not open a microphone. " + "; ".join(failures[-5:]))


def transcribe_vosk(audio, recognizer):
    """Retain every completed segment, not only the final segment."""
    import json
    segments = []
    words = []
    for start in range(0, len(audio), 4000):
        if recognizer.AcceptWaveform(audio[start:start + 4000].tobytes()):
            segments.append(json.loads(recognizer.Result()))
    segments.append(json.loads(recognizer.FinalResult()))
    for segment in segments:
        words.extend(segment.get("result") or [])
    return {"text": " ".join(s.get("text", "").strip() for s in segments
                             if s.get("text", "").strip()), "result": words}
