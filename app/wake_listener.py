"""Opt-in, local Vosk wake-word listener using TRON's microphone policy."""

import json
import math
import queue
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd
from vosk import KaldiRecognizer

from app.audio_input import (
    VOSK_RATE,
    VOICE_ACTIVITY_THRESHOLD,
    preferred_capture_formats,
    _devices_and_host_apis,
    preferred_input_devices,
    to_vosk_audio,
    voice_activity_level,
)
from app.voice_diagnostics import voice_diagnostic

WAKE_PHRASES = ("tron", "hey tron")
WAKE_GRAMMAR = json.dumps([*WAKE_PHRASES, "[unk]"])
MAX_WAKE_UTTERANCE_SECONDS = 60
MAX_QUEUED_AUDIO_FRAMES = 64
WAKE_COMMAND_OVERLAP_SECONDS = 0.08
# Keep a bounded second of quiet pre-onset audio. The stream uses 200 ms
# frames, so the previous two-frame window could lose a longer quiet onset.
WAKE_PRE_ROLL_SECONDS = 1.0
MAX_WAKE_PRE_ROLL_SAMPLES = int(VOSK_RATE * WAKE_PRE_ROLL_SECONDS)
# The 80 ms guard keeps a short wake-word tail out of the activity check while
# preserving the original conservative 150 ms confirmation interval. A short
# command inside that interval is accepted only after a clear quiet gap.
WAKE_COMMAND_CONFIRMATION_SECONDS = 0.15
EARLY_COMMAND_SILENCE_GAP_SECONDS = 0.02
MIN_WAKE_VOICE_THRESHOLD = 60
# A constrained Vosk recognizer can finalize the wake phrase at a short pause,
# before the user starts the command. Keep the same microphone stream open for
# a brief command window instead of handing off an empty buffer immediately.
POST_WAKE_COMMAND_WAIT_SECONDS = 2.0
POST_WAKE_COMMAND_SILENCE_SECONDS = 0.65


class WakeWordUnsupportedError(RuntimeError):
    """Raised when the selected Vosk model cannot represent the wake phrase."""


def create_wake_recognizer(model):
    """Create a grammar-constrained recognizer or report missing vocabulary."""
    missing_words = [
        word for word in {part for phrase in WAKE_PHRASES for part in phrase.split()}
        if model.vosk_model_find_word(word) < 0
    ]
    if missing_words:
        raise WakeWordUnsupportedError(
            "The Vosk model does not contain wake phrase word(s): "
            + ", ".join(missing_words)
        )
    try:
        return KaldiRecognizer(model, VOSK_RATE, WAKE_GRAMMAR)
    except Exception as exc:
        raise WakeWordUnsupportedError(
            f"Vosk could not create a grammar for {', '.join(WAKE_PHRASES)}: {exc}"
        ) from exc


def _normalize_text(text):
    return " ".join("".join(
        character if character.isalnum() else " " for character in text.casefold()
    ).split())


def _wake_end_sample_in_utterance(result, detected_phrase, segment_samples,
                                  utterance_start_sample, utterance_samples):
    """Map grammar word timing onto the exact buffered 16 kHz utterance."""
    expected_words = detected_phrase.split()
    words = result.get("result") if isinstance(result, dict) else None
    if not expected_words or not isinstance(words, list) or len(words) != len(expected_words):
        return None
    previous_start = previous_end = -1.0
    last_end = None
    segment_duration = segment_samples / VOSK_RATE
    for expected, item in zip(expected_words, words):
        if not isinstance(item, dict) or _normalize_text(item.get("word", "")) != expected:
            return None
        try:
            start = float(item["start"])
            end = float(item["end"])
        except (KeyError, TypeError, ValueError):
            return None
        if (not math.isfinite(start) or not math.isfinite(end)
                or start < 0 or end <= start or start < previous_start
                or end < previous_end or end > segment_duration):
            return None
        previous_start, previous_end = start, end
        last_end = end

    end_in_segment = round(last_end * VOSK_RATE)
    end_in_utterance = end_in_segment - utterance_start_sample
    if not 0 < end_in_utterance < utterance_samples:
        return None
    return end_in_utterance


def _adaptive_voice_threshold(noise_frames):
    """Set a conservative VAD threshold relative to buffered room noise."""
    frames = [np.asarray(frame, dtype=np.int16).reshape(-1) for frame in noise_frames]
    noise = voice_activity_level(np.concatenate(frames)) if frames else 0.0
    threshold = max(
        MIN_WAKE_VOICE_THRESHOLD,
        min(VOICE_ACTIVITY_THRESHOLD, round(noise * 1.5)),
    )
    return threshold, noise


def _post_wake_activity(utterance, wake_end_sample, vad_threshold):
    samples = np.asarray(utterance, dtype=np.int16).reshape(-1)
    if wake_end_sample is None or not 0 <= wake_end_sample < len(samples):
        return {"available_samples": 0, "max_rms": 0.0, "voiced_blocks": 0}
    confirmation = int(round(WAKE_COMMAND_CONFIRMATION_SECONDS * VOSK_RATE))
    after_wake = samples[min(len(samples), wake_end_sample + confirmation):]
    block_size = max(1, VOSK_RATE // 10)
    levels = [
        voice_activity_level(after_wake[i:i + block_size])
        for i in range(0, len(after_wake), block_size)
    ]
    return {
        "available_samples": len(after_wake),
        "max_rms": max(levels, default=0.0),
        "voiced_blocks": sum(level >= vad_threshold for level in levels),
    }


def _has_early_post_wake_speech(utterance, wake_end_sample, vad_threshold):
    """Allow brief speech before 150 ms only when it follows a clear quiet gap."""
    samples = np.asarray(utterance, dtype=np.int16).reshape(-1)
    guard = int(round(WAKE_COMMAND_OVERLAP_SECONDS * VOSK_RATE))
    confirmation = int(round(WAKE_COMMAND_CONFIRMATION_SECONDS * VOSK_RATE))
    start = min(len(samples), wake_end_sample + guard)
    end = min(len(samples), wake_end_sample + confirmation)
    block_size = max(1, VOSK_RATE // 100)  # 10 ms analysis windows
    quiet_needed = max(1, round(EARLY_COMMAND_SILENCE_GAP_SECONDS * 100))
    quiet_blocks = 0
    voiced_after_gap = 0
    for offset in range(start, end, block_size):
        block = samples[offset:min(end, offset + block_size)]
        if voice_activity_level(block) < vad_threshold:
            quiet_blocks += 1
            continue
        if quiet_blocks >= quiet_needed:
            voiced_after_gap += len(block)
    return voiced_after_gap >= round(0.02 * VOSK_RATE)


def _command_audio_after_wake(utterance, wake_end_sample, vad_threshold=None):
    """Return overlapped post-wake audio only when speech follows the wake."""
    if wake_end_sample is None:
        return None
    if vad_threshold is None:
        vad_threshold = VOICE_ACTIVITY_THRESHOLD
    samples = np.asarray(utterance, dtype=np.int16).reshape(-1)
    if not isinstance(wake_end_sample, int) or not 0 < wake_end_sample < len(samples):
        return None
    overlap = int(round(WAKE_COMMAND_OVERLAP_SECONDS * VOSK_RATE))
    start = max(0, wake_end_sample - overlap)
    # Require actual voice after the overlap. This prevents the trailing part of
    # “TRON” from being mistaken for a command when the user only said the wake.
    activity = _post_wake_activity(samples, wake_end_sample, vad_threshold)
    if (activity["voiced_blocks"] == 0
            and not _has_early_post_wake_speech(
                samples, wake_end_sample, vad_threshold
            )):
        return None
    return samples[start:].copy()


class WakeListener:
    """Stream microphone audio to a local, phrase-constrained Vosk recognizer."""

    def __init__(self, model, on_wake=None, status_callback=None,
                 recognizer_factory=create_wake_recognizer):
        self.model = model
        self.on_wake = on_wake or (lambda *_args: None)
        self.status_callback = status_callback or print
        self.recognizer_factory = recognizer_factory
        self.recognizer = None
        self.stream = None
        self.device_name = None
        self.device_index = None
        self.sample_rate = None
        self.channels = None
        self.active = False
        self.error = None
        self._stopping = threading.Event()
        self._stream_failed = threading.Event()
        self._monitor_thread = None
        self._lock = threading.RLock()
        self._wake_reported = False
        self._wake_callback_sent = False
        self._pending_wake = None
        self._pre_roll = deque()
        self._pre_roll_samples = 0
        self._utterance_audio = []
        self._utterance_active = False
        self._utterance_samples = 0
        self._utterance_start_sample = None
        self._recognizer_samples = 0
        self._frames_received = 0
        self._audio_queue = queue.Queue(maxsize=MAX_QUEUED_AUDIO_FRAMES)
        # Counts frames accepted from PortAudio until the worker has finished
        # adding them to the correct recognizer/buffer. Queue emptiness alone
        # cannot account for a frame already dequeued by the worker.
        self._frame_lock = threading.RLock()
        self._accepted_audio_frames = 0
        self._audio_idle = threading.Event()
        self._audio_idle.set()
        self._audio_worker = None

    def _status(self, message):
        self.status_callback(message)

    def start(self):
        """Open the first working compatible input device and begin listening."""
        with self._lock:
            if self.active:
                return self.device_name

            self.recognizer = self.recognizer_factory(self.model)
            if hasattr(self.recognizer, "SetWords"):
                self.recognizer.SetWords(True)
            devices, host_apis = _devices_and_host_apis()
            candidates = preferred_input_devices(
                devices, host_apis, sd.default.device[0]
            )
            if not candidates:
                raise RuntimeError("No compatible microphone input devices were found.")

            failures = []
            self._stopping.clear()
            self._stream_failed.clear()
            self._wake_reported = False
            self._wake_callback_sent = False
            self._pending_wake = None
            self._pre_roll.clear()
            self._pre_roll_samples = 0
            self._utterance_audio.clear()
            self._utterance_active = False
            self._utterance_samples = 0
            self._utterance_start_sample = None
            self._recognizer_samples = 0
            self._frames_received = 0
            self._audio_queue = queue.Queue(maxsize=MAX_QUEUED_AUDIO_FRAMES)
            with self._frame_lock:
                self._accepted_audio_frames = 0
                self._audio_idle.set()

            for device_index, device in candidates:
                device_name = str(device.get("name", f"Device {device_index}"))
                for sample_rate, channels in preferred_capture_formats(device, host_apis):
                    stream = None
                    try:
                        sd.check_input_settings(
                            device=device_index, samplerate=sample_rate,
                            channels=channels, dtype="int16"
                        )
                        stream = sd.RawInputStream(
                            device=device_index,
                            samplerate=sample_rate,
                            channels=channels,
                            dtype="int16",
                            blocksize=max(1, int(sample_rate * 0.2)),
                            callback=self._audio_callback,
                        )
                        # PortAudio may invoke the callback during start(). Set
                        # every field it reads before starting the stream.
                        self.stream = stream
                        self.sample_rate = sample_rate
                        self.channels = channels
                        self.device_index = device_index
                        self.device_name = device_name
                        self._audio_worker = threading.Thread(
                            target=self._process_audio_queue, daemon=True
                        )
                        self._audio_worker.start()
                        stream.start()
                        self.active = True
                        self.error = None
                        self._status(
                            f"Microphone active: {device_name} (device {device_index}, "
                            f"{sample_rate} Hz, {channels} channel(s)); listening locally "
                            f"for {' or '.join(repr(p) for p in WAKE_PHRASES)}. "
                            "Press Ctrl+C to stop."
                        )
                        self._monitor_thread = threading.Thread(
                            target=self._monitor_stream, daemon=True
                        )
                        self._monitor_thread.start()
                        return device_name
                    except Exception as exc:
                        if self.stream is stream:
                            self.stream = None
                        self.active = False
                        self._stopping.set()
                        worker = self._audio_worker
                        if worker and worker is not threading.current_thread():
                            worker.join(timeout=1)
                        self._audio_worker = None
                        self._close_stream(stream)
                        self._stopping.clear()
                        self._audio_queue = queue.Queue(maxsize=MAX_QUEUED_AUDIO_FRAMES)
                        with self._frame_lock:
                            self._accepted_audio_frames = 0
                            self._audio_idle.set()
                        failures.append(
                            f"{device_name} at {sample_rate} Hz/{channels} ch: {exc}"
                        )
                        self._status(f"Microphone unavailable ({failures[-1]})")

            self._status("Microphone inactive: no compatible device could be opened.")
            raise RuntimeError(
                "Could not start the wake listener. " + "; ".join(failures[-5:])
            )

    def _audio_callback(self, indata, frames, time_info, status):
        del frames, time_info
        with self._frame_lock:
            if self._stopping.is_set() or self._stream_failed.is_set():
                return sd.CallbackAbort
            try:
                self._audio_queue.put_nowait(
                    (bytes(indata), str(status) if status else "")
                )
                self._accepted_audio_frames += 1
                self._audio_idle.clear()
                return
            except queue.Full:
                self.error = RuntimeError(
                    "Audio processing could not keep up; microphone frames were queued too slowly."
                )
                self._stream_failed.set()
                self._status(f"Wake listener error: {self.error}")
                return sd.CallbackAbort
            except Exception as exc:
                self.error = exc
                self._stream_failed.set()
                self._status(f"Wake listener error: {type(exc).__name__}: {exc}")
                return sd.CallbackAbort

    def _process_audio_queue(self):
        while not self._stopping.is_set():
            try:
                raw_frame, backend_status = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                self._process_audio_frame(raw_frame, backend_status)
            except Exception as exc:
                self.error = exc
                self._stream_failed.set()
                self._status(f"Wake listener error: {type(exc).__name__}: {exc}")
                return
            finally:
                with self._frame_lock:
                    self._accepted_audio_frames = max(
                        0, self._accepted_audio_frames - 1
                    )
                    if self._accepted_audio_frames == 0:
                        self._audio_idle.set()

    def _process_audio_frame(self, raw_frame, backend_status=""):
        if backend_status:
            self._status(f"Microphone status: {backend_status}")
        samples = to_vosk_audio(raw_frame, self.sample_rate, self.channels)
        self._frames_received += 1
        if self._frames_received == 1:
            self._status(
                f"Audio input active: receiving frames from {self.device_name} "
                f"at {self.sample_rate} Hz."
            )
        # Once the grammar recognizer has finalized the wake phrase, continue
        # consuming frames from this stream. Opening the command listener here
        # would risk both a microphone race and dropping the first command word.
        if self._pending_wake is not None:
            self._process_post_wake_frame(samples)
            return
        level = voice_activity_level(samples)
        if level >= VOICE_ACTIVITY_THRESHOLD and not self._utterance_active:
            self._utterance_audio = list(self._pre_roll)
            self._utterance_samples = sum(len(frame) for frame in self._utterance_audio)
            self._utterance_start_sample = max(
                0, self._recognizer_samples - self._utterance_samples
            )
            self._utterance_active = True
        if self._utterance_active:
            self._utterance_audio.append(samples.copy())
            self._utterance_samples += len(samples)
            if self._utterance_samples > VOSK_RATE * MAX_WAKE_UTTERANCE_SECONDS:
                raise RuntimeError(
                    "Wake utterance exceeded the 60-second in-memory buffer limit."
                )
        else:
            self._append_pre_roll(samples)

        self._recognizer_samples += len(samples)
        if self.recognizer.AcceptWaveform(samples.tobytes()):
            result = json.loads(self.recognizer.Result())
            detected_phrase = _normalize_text(result.get("text", ""))
            if detected_phrase in WAKE_PHRASES:
                with self._lock:
                    if not self._wake_reported and not self._stopping.is_set():
                        self._wake_reported = True
                        self._status(f"Wake phrase detected: '{detected_phrase}'.")
                        if self._utterance_audio:
                            utterance = np.concatenate(self._utterance_audio)
                            utterance_start_sample = self._utterance_start_sample
                        else:
                            # Even when no frame passed the fixed activation
                            # threshold, use the bounded rolling audio instead
                            # of only the final frame that triggered Vosk.
                            utterance = (
                                np.concatenate(self._pre_roll)
                                if self._pre_roll else samples.copy()
                            )
                            utterance_start_sample = max(
                                0, self._recognizer_samples - self._pre_roll_samples
                            )
                        vad_threshold, noise_rms = _adaptive_voice_threshold(
                            self._pre_roll
                        )
                        wake_end = None
                        if utterance_start_sample is not None:
                            wake_end = _wake_end_sample_in_utterance(
                                result, detected_phrase, self._recognizer_samples,
                                utterance_start_sample, len(utterance)
                            )
                        complete_utterance = bool(
                            self._utterance_active or wake_end is not None
                        )
                        command_audio = _command_audio_after_wake(
                            utterance, wake_end, vad_threshold
                        )
                        same_segment_activity = _post_wake_activity(
                            utterance, wake_end, vad_threshold
                        )
                        word_timings = result.get("result")
                        wake_end_segment_seconds = None
                        if isinstance(word_timings, list) and word_timings:
                            try:
                                wake_end_segment_seconds = float(word_timings[-1]["end"])
                            except (KeyError, TypeError, ValueError):
                                pass
                        voice_diagnostic(
                            "wake-segment",
                            device=self.device_name,
                            input_rate_hz=self.sample_rate,
                            channels=self.channels,
                            vosk_rate_hz=VOSK_RATE,
                            wake_transcript=result.get("text", ""),
                            word_timings=word_timings,
                            recognizer_segment_samples=self._recognizer_samples,
                            recognizer_segment_duration_seconds=(
                                self._recognizer_samples / VOSK_RATE
                            ),
                            utterance_start_sample=utterance_start_sample,
                            utterance_start_in_segment_seconds=(
                                utterance_start_sample / VOSK_RATE
                                if utterance_start_sample is not None else None
                            ),
                            utterance_samples=len(utterance),
                            utterance_duration_seconds=len(utterance) / VOSK_RATE,
                            utterance_rms=voice_activity_level(utterance),
                            utterance_peak=(
                                int(np.max(np.abs(utterance.astype(np.int32))))
                                if len(utterance) else 0
                            ),
                            wake_end_sample_in_utterance=wake_end,
                            wake_end_in_segment_seconds=wake_end_segment_seconds,
                            wake_end_seconds=(wake_end / VOSK_RATE if wake_end is not None else None),
                            vad_noise_rms=noise_rms,
                            vad_threshold=vad_threshold,
                            utterance_vad_active=self._utterance_active,
                            same_segment_post_wake_samples=(
                                same_segment_activity["available_samples"]
                            ),
                            same_segment_post_wake_max_rms=(
                                same_segment_activity["max_rms"]
                            ),
                            same_segment_post_wake_voiced_blocks=(
                                same_segment_activity["voiced_blocks"]
                            ),
                            command_segment_samples=(
                                len(command_audio) if command_audio is not None else 0
                            ),
                            command_segment_seconds=(
                                len(command_audio) / VOSK_RATE
                                if command_audio is not None else 0
                            ),
                            command_from_same_segment=command_audio is not None,
                        )
                        self._pending_wake = self._make_pending_wake(
                            utterance, complete_utterance,
                            vad_threshold, noise_rms, command_audio,
                        )
                        voice_diagnostic(
                            "post-wake-window-start",
                            stream_active=self.active,
                            queue_depth=self._audio_queue.qsize(),
                            target_wait_seconds=POST_WAKE_COMMAND_WAIT_SECONDS,
                            vad_threshold=vad_threshold,
                            noise_rms=noise_rms,
                            initial_samples=(
                                len(command_audio) if command_audio is not None else 0
                            ),
                        )
                        self._status(
                            "Wake phrase detected; listening briefly for the rest of your request."
                        )
                return
            self._pre_roll.clear()
            self._pre_roll_samples = 0
            self._utterance_audio.clear()
            self._utterance_active = False
            self._utterance_samples = 0
            self._utterance_start_sample = None
            self._recognizer_samples = 0

    def _append_pre_roll(self, samples):
        """Append int16 samples while keeping no more than one second in memory."""
        frame = np.asarray(samples, dtype=np.int16).reshape(-1)
        if not len(frame):
            return
        if len(frame) > MAX_WAKE_PRE_ROLL_SAMPLES:
            frame = frame[-MAX_WAKE_PRE_ROLL_SAMPLES:]
        frame = frame.copy()
        self._pre_roll.append(frame)
        self._pre_roll_samples += len(frame)
        excess = self._pre_roll_samples - MAX_WAKE_PRE_ROLL_SAMPLES
        while excess > 0:
            oldest = self._pre_roll[0]
            if len(oldest) <= excess:
                self._pre_roll.popleft()
                self._pre_roll_samples -= len(oldest)
                excess -= len(oldest)
            else:
                self._pre_roll[0] = oldest[excess:].copy()
                self._pre_roll_samples -= excess
                excess = 0

    def _process_post_wake_frame(self, samples):
        with self._lock:
            self._process_post_wake_frame_locked(samples)

    def _make_pending_wake(self, utterance, complete, threshold, noise_rms,
                           initial_command_audio=None):
        """Build a bounded post-wake buffer, optionally seeded by same-segment speech."""
        if initial_command_audio is not None and len(initial_command_audio):
            initial = np.asarray(initial_command_audio, dtype=np.int16).reshape(-1).copy()
            first_voice_start = 0
            last_voice_end = len(initial)
            voice_frames = 1
            max_frame_rms = voice_activity_level(initial)
            last_voice_at = time.monotonic()
            frames = [initial]
            samples = len(initial)
        else:
            first_voice_start = None
            last_voice_end = None
            voice_frames = 0
            max_frame_rms = 0.0
            last_voice_at = None
            frames = []
            samples = 0
        return {
            "utterance": utterance,
            "complete": complete,
            "frames": frames,
            "samples": samples,
            "first_voice_start": first_voice_start,
            "last_voice_end": last_voice_end,
            "frames_received": 0,
            "voice_frames": voice_frames,
            "max_frame_rms": max_frame_rms,
            "threshold": threshold,
            "noise_rms": noise_rms,
            "started_at": time.monotonic(),
            "last_voice_at": last_voice_at,
        }

    def _process_post_wake_frame_locked(self, samples):
        pending = self._pending_wake
        if pending is None or self._stopping.is_set():
            return
        frame_start = pending["samples"]
        pending["frames"].append(samples.copy())
        pending["samples"] += len(samples)
        pending["frames_received"] += 1
        if pending["samples"] > VOSK_RATE * MAX_WAKE_UTTERANCE_SECONDS:
            self._status("Post-wake command capture exceeded the in-memory buffer limit.")
            self._complete_wake(
                pending["utterance"], pending["complete"], None,
                exit_reason="buffer-limit",
            )
            return
        level = voice_activity_level(samples)
        is_voice = level >= pending["threshold"]
        pending["max_frame_rms"] = max(pending["max_frame_rms"], level)
        voice_diagnostic(
            "post-wake-frame",
            frame_number=pending["frames_received"],
            frame_samples=len(samples),
            samples_received=pending["samples"],
            frame_rms=level,
            vad_threshold=pending["threshold"],
            voice_activity=is_voice,
        )
        if is_voice:
            pending["voice_frames"] += 1
            if pending["first_voice_start"] is None:
                pending["first_voice_start"] = frame_start
            pending["last_voice_end"] = pending["samples"]
            pending["last_voice_at"] = time.monotonic()
            return

        if pending["first_voice_start"] is not None:
            silence_samples = pending["samples"] - pending["last_voice_end"]
            if silence_samples >= round(POST_WAKE_COMMAND_SILENCE_SECONDS * VOSK_RATE):
                post_audio = np.concatenate(pending["frames"])
                # Keep the whole bounded post-endpoint buffer. The first voiced
                # frame can follow a quiet command onset by more than a short
                # overlap, and this buffer starts after Vosk finalized wake.
                self._complete_wake(
                    pending["utterance"], pending["complete"], post_audio,
                    exit_reason="command-speech-ended",
                )
                return
        elif pending["samples"] >= round(POST_WAKE_COMMAND_WAIT_SECONDS * VOSK_RATE):
            # Wake-only audio remains a wake event with no command. The desktop
            # presents its existing single repeat-request fallback.
            self._complete_wake(
                pending["utterance"], pending["complete"], None,
                exit_reason="no-voice-activity-timeout",
            )

    def _complete_wake(self, utterance, complete, command_audio, exit_reason="same-segment-command"):
        """Stop capture and deliver exactly one wake event to the UI thread."""
        with self._lock:
            with self._frame_lock:
                if (self._wake_callback_sent or self._stopping.is_set()
                        or self._accepted_audio_frames
                        # This is an additional queued-frame check, not the
                        # in-flight guarantee; accepted_audio_frames covers both.
                        or not self._audio_queue.empty()):
                    return False
                self._wake_callback_sent = True
                pending = self._pending_wake
                if pending is not None:
                    voice_diagnostic(
                        "post-wake-window-end",
                        exit_reason=exit_reason,
                        frames_received=pending["frames_received"],
                        samples_received=pending["samples"],
                        voice_frames=pending["voice_frames"],
                        max_frame_rms=pending["max_frame_rms"],
                        vad_threshold=pending["threshold"],
                        elapsed_seconds=time.monotonic() - pending["started_at"],
                        command_audio_samples=(
                            len(command_audio) if command_audio is not None else 0
                        ),
                    )
                self._pending_wake = None
                self._stopping.set()
                command_samples = len(command_audio) if command_audio is not None else 0
                voice_diagnostic(
                    "wake-handoff",
                    input_rate_hz=self.sample_rate,
                    channels=self.channels,
                    command_samples_16khz=command_samples,
                    command_duration_seconds=command_samples / VOSK_RATE,
                    command_rms=(
                        voice_activity_level(command_audio)
                        if command_audio is not None else 0
                    ),
                    has_command_audio=bool(command_samples),
                    exit_reason=exit_reason,
                    post_wake_frames=(
                        0 if pending is None else pending["frames_received"]
                    ),
                    post_wake_samples=(
                        0 if pending is None else pending["samples"]
                    ),
                    post_wake_voice_frames=(
                        0 if pending is None else pending["voice_frames"]
                    ),
                    post_wake_max_frame_rms=(
                        0 if pending is None else pending["max_frame_rms"]
                    ),
                    post_wake_elapsed_seconds=(
                        0 if pending is None
                        else time.monotonic() - pending["started_at"]
                    ),
                )
                self.on_wake(utterance, complete, command_audio)
                return True

    def _monitor_stream(self):
        while not self._stopping.wait(0.1):
            if self._stream_failed.is_set():
                self._close_after_error()
                return
            with self._lock:
                pending = self._pending_wake
                if pending is None:
                    continue
                now = time.monotonic()
                if (pending["first_voice_start"] is None
                        and now - pending["started_at"] >= POST_WAKE_COMMAND_WAIT_SECONDS
                        and self._audio_queue.empty()):
                    completed = self._complete_wake(
                        pending["utterance"], pending["complete"], None,
                        exit_reason="no-voice-activity-wall-timeout",
                    )
                    if completed:
                        return
                if (pending["first_voice_start"] is not None
                        and pending["last_voice_at"] is not None
                        and now - pending["last_voice_at"] >= POST_WAKE_COMMAND_SILENCE_SECONDS
                        and self._audio_queue.empty()):
                    post_audio = np.concatenate(pending["frames"])
                    completed = self._complete_wake(
                        pending["utterance"], pending["complete"], post_audio,
                        exit_reason="command-speech-wall-silence-timeout",
                    )
                    if completed:
                        return

    def _close_after_error(self):
        with self._lock:
            stream = self.stream
            self.stream = None
            self.active = False
        self._close_stream(stream)
        self._status("Microphone inactive; wake listener stopped after an error.")

    @staticmethod
    def _close_stream(stream):
        if stream is None:
            return
        try:
            stream.stop()
        except Exception:
            pass
        try:
            stream.close()
        except Exception:
            pass

    def stop(self):
        """Stop capture and release the input stream; safe to call repeatedly."""
        pending = self._pending_wake
        if pending is not None:
            voice_diagnostic(
                "post-wake-window-interrupted",
                exit_reason="listener-stop",
                frames_received=pending["frames_received"],
                samples_received=pending["samples"],
                voice_frames=pending["voice_frames"],
                stream_active=self.active,
            )
        with self._frame_lock:
            self._stopping.set()
        with self._lock:
            stream = self.stream
            self.stream = None
            was_active = self.active
            self.active = False
        self._close_stream(stream)
        if was_active:
            self._status("Microphone inactive; wake listener stopped.")
        monitor = self._monitor_thread
        if monitor and monitor is not threading.current_thread():
            monitor.join(timeout=1)
        worker = self._audio_worker
        if worker and worker is not threading.current_thread():
            worker.join(timeout=1)
        self._audio_worker = None
