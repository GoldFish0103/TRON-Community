"""Local streaming Vosk capture for active multi-turn conversations."""

import json
import os
import queue
import re
import threading
import time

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

MAX_QUEUED_AUDIO_FRAMES = 64
MAX_DIAGNOSTIC_SEGMENT_SECONDS = 30


class ConversationListener:
    """Capture one endpoint-delimited utterance, or stop after silence."""

    def __init__(self, model, on_utterance, on_timeout, silence_timeout=12,
                 status_callback=None, recognizer_factory=KaldiRecognizer):
        self.model = model
        self.on_utterance = on_utterance
        self.on_timeout = on_timeout
        self.silence_timeout = silence_timeout
        self.status_callback = status_callback or print
        self.recognizer = recognizer_factory(model, VOSK_RATE)
        if hasattr(self.recognizer, "SetWords"):
            self.recognizer.SetWords(True)
        self.stream = None
        self.device_name = None
        self.device_index = None
        self.sample_rate = None
        self.channels = None
        self.active = False
        self.error = None
        self._last_voice_time = time.monotonic()
        self._stopping = threading.Event()
        self._stream_failed = threading.Event()
        self._monitor_thread = None
        self._frames_received = 0
        self._samples_received = 0
        self._segment_samples = 0
        self._segment_sum_squares = 0.0
        self._segment_peak = 0
        self._audio_queue = queue.Queue(maxsize=MAX_QUEUED_AUDIO_FRAMES)
        self._audio_worker = None
        # The capture lock makes "accepted by callback" a precise boundary:
        # shutdown first closes the gate, then the worker accounts for every
        # frame accepted before that boundary.
        self._capture_lock = threading.RLock()
        self._accepting_frames = False
        self._shutdown_mode = None
        self._completion_sent = False
        self._endpoint_discarded_frames = 0
        self._timeout_drained_frames = 0
        self._diagnostic_comparison_enabled = (
            os.environ.get("TRON_VOICE_DIAGNOSTICS") == "1"
        )
        self._diagnostic_segment_audio = (
            bytearray() if self._diagnostic_comparison_enabled else None
        )
        self._diagnostic_segment_too_long = False
        self._diagnostic_comparison_lock = threading.Lock()

    def _status(self, message):
        self.status_callback(message)

    def start(self):
        if self.active:
            return self.device_name
        devices, host_apis = _devices_and_host_apis()
        candidates = preferred_input_devices(
            devices, host_apis, sd.default.device[0]
        )
        if not candidates:
            raise RuntimeError("No compatible microphone input devices were found.")

        failures = []
        self._stopping.clear()
        self._stream_failed.clear()
        self._last_voice_time = time.monotonic()
        self._frames_received = 0
        self._samples_received = 0
        self._segment_samples = 0
        self._segment_sum_squares = 0.0
        self._segment_peak = 0
        self._reset_diagnostic_segment()
        self._audio_queue = queue.Queue(maxsize=MAX_QUEUED_AUDIO_FRAMES)
        with self._capture_lock:
            self._accepting_frames = True
            self._shutdown_mode = None
            self._completion_sent = False
            self._endpoint_discarded_frames = 0
            self._timeout_drained_frames = 0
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
                    # A backend can call back from inside start(). Publish the
                    # selected format before the callback converts its first frame.
                    self.stream = stream
                    self.device_index = device_index
                    self.device_name = device_name
                    self.sample_rate = sample_rate
                    self.channels = channels
                    self._audio_worker = threading.Thread(
                        target=self._process_audio_queue, daemon=True
                    )
                    self._audio_worker.start()
                    stream.start()
                    self.active = True
                    self.error = None
                    self._status(
                        f"Microphone active: {device_name} (device {device_index}); "
                        "listening for your next sentence."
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
                    with self._capture_lock:
                        self._accepting_frames = False
                        self._shutdown_mode = "cancel"
                    worker = self._audio_worker
                    if worker and worker is not threading.current_thread():
                        worker.join(timeout=1)
                    self._audio_worker = None
                    self._stopping.clear()
                    self._audio_queue = queue.Queue(maxsize=MAX_QUEUED_AUDIO_FRAMES)
                    failures.append(
                        f"{device_name} at {sample_rate} Hz/{channels} ch: {exc}"
                    )
                    self._close_stream(stream)
                    self._status(f"Microphone unavailable ({failures[-1]})")

        self._status("Microphone inactive: no compatible device could be opened.")
        raise RuntimeError(
            "Could not start conversation listening. " + "; ".join(failures[-5:])
        )

    def _audio_callback(self, indata, frames, time_info, status):
        del frames, time_info
        with self._capture_lock:
            if not self._accepting_frames or self._stream_failed.is_set():
                return sd.CallbackAbort
            try:
                self._audio_queue.put_nowait(
                    (bytes(indata), str(status) if status else "")
                )
                return
            except queue.Full:
                self.error = RuntimeError(
                    "Audio processing could not keep up; microphone frames were queued too slowly."
                )
                self._stream_failed.set()
                self._accepting_frames = False
                self._shutdown_mode = "error"
                self._stopping.set()
                self._status(f"Conversation audio error: {self.error}")
                return sd.CallbackAbort
            except Exception as exc:
                self.error = exc
                self._stream_failed.set()
                self._accepting_frames = False
                self._shutdown_mode = "error"
                self._stopping.set()
                self._status(f"Conversation audio error: {type(exc).__name__}: {exc}")
                return sd.CallbackAbort

    def _process_audio_queue(self):
        while True:
            try:
                raw_frame, backend_status = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                mode = self._current_shutdown_mode()
                if mode == "timeout":
                    self._finish_timeout()
                    return
                if mode == "error":
                    self._request_shutdown("error")
                    self._discard_queued_frames("error")
                    self._status("Microphone inactive; conversation stopped after an error.")
                    return
                if mode in {"cancel", "endpoint", "completed"}:
                    return
                continue
            mode = self._current_shutdown_mode()
            if mode in {"cancel", "error", "endpoint", "completed"}:
                # A dequeued frame is still accounted for, but cancellation,
                # errors, and endpoint boundaries prohibit feeding it onward.
                if mode == "endpoint":
                    self._endpoint_discarded_frames += 1
                self._diagnose_discarded_frames(mode, 1, len(raw_frame))
                continue
            if mode == "timeout":
                self._timeout_drained_frames += 1
            try:
                self._process_audio_frame(raw_frame, backend_status)
            except Exception as exc:
                self.error = exc
                self._stream_failed.set()
                self._status(f"Conversation audio error: {type(exc).__name__}: {exc}")
                self._request_shutdown("error")
                self._discard_queued_frames("error")
                return

    def _process_audio_frame(self, raw_frame, backend_status=""):
        mode = self._current_shutdown_mode()
        if mode in {"cancel", "endpoint", "error", "completed"}:
            if mode == "endpoint":
                self._endpoint_discarded_frames += 1
            self._diagnose_discarded_frames(mode, 1, len(raw_frame))
            return
        if backend_status:
            self._status(f"Microphone status: {backend_status}")
        audio = to_vosk_audio(raw_frame, self.sample_rate, self.channels)
        audio_bytes = audio.tobytes()
        if self._diagnostic_segment_audio is not None:
            self._buffer_diagnostic_audio(audio_bytes)
        self._frames_received += 1
        self._samples_received += len(audio)
        self._segment_samples += len(audio)
        frame_rms = voice_activity_level(audio)
        self._segment_sum_squares += frame_rms * frame_rms * len(audio)
        if len(audio):
            self._segment_peak = max(
                self._segment_peak, abs(int(audio.max())), abs(int(audio.min()))
            )
        if self._frames_received == 1:
            self._status(
                f"Audio input active: receiving frames from {self.device_name} "
                f"at {self.sample_rate} Hz."
            )
        if voice_activity_level(audio) >= VOICE_ACTIVITY_THRESHOLD:
            self._last_voice_time = time.monotonic()
        if self.recognizer.AcceptWaveform(audio_bytes):
            result = json.loads(self.recognizer.Result())
            text = result.get("text", "").strip()
            segment_samples = self._segment_samples
            voice_diagnostic(
                "follow-up-segment",
                device=self.device_name,
                input_rate_hz=self.sample_rate,
                channels=self.channels,
                vosk_rate_hz=VOSK_RATE,
                frames_received=self._frames_received,
                stream_samples_16khz=self._samples_received,
                stream_duration_seconds=self._samples_received / VOSK_RATE,
                segment_samples_16khz=segment_samples,
                segment_duration_seconds=segment_samples / VOSK_RATE,
                segment_rms=(
                    (self._segment_sum_squares / segment_samples) ** 0.5
                    if segment_samples else 0
                ),
                segment_peak=self._segment_peak,
                final_transcript=text,
                word_timings=result.get("result"),
            )
            if self._diagnostic_comparison_enabled:
                try:
                    self._schedule_diagnostic_comparison(text, segment_samples)
                except Exception as exc:
                    # The opt-in comparison must never interrupt normal capture.
                    voice_diagnostic(
                        "follow-up-ab-comparison-error",
                        error=f"{type(exc).__name__}: {exc}",
                    )
            self._segment_samples = 0
            self._segment_sum_squares = 0.0
            self._segment_peak = 0
            self._reset_diagnostic_segment()
            if text and not self._is_wake_only(text):
                self._finish_endpoint(text)

    @staticmethod
    def _is_wake_only(text):
        normalized = " ".join(re.findall(r"[a-z0-9]+", text.casefold()))
        return normalized in {"tron", "hey tron"}

    def _current_shutdown_mode(self):
        with self._capture_lock:
            return self._shutdown_mode

    def _request_shutdown(self, mode):
        """Close capture to new frames; accepted frames remain for worker policy."""
        with self._capture_lock:
            current = self._shutdown_mode
            if current in {"endpoint", "completed", "cancel"}:
                return False
            if current == "error" and mode not in {"error", "cancel"}:
                return False
            # An endpoint found while draining a timeout takes precedence and
            # establishes a clean Vosk boundary without a second FinalResult.
            if current == "timeout" and mode not in {"endpoint", "cancel", "error"}:
                return False
            changed = current != mode
            if current != "error":
                self._shutdown_mode = mode
            self._accepting_frames = False
            self._stopping.set()
            stream = self.stream
            self.stream = None
            self.active = False
        self._close_stream(stream)
        return changed

    def _diagnose_discarded_frames(self, reason, frame_count, byte_count):
        if frame_count:
            voice_diagnostic(
                "follow-up-queued-audio-accounted",
                reason=reason,
                frame_count=frame_count,
                byte_count=byte_count,
            )

    def _discard_queued_frames(self, reason):
        frame_count = 0
        byte_count = 0
        while True:
            try:
                raw_frame, _status = self._audio_queue.get_nowait()
            except queue.Empty:
                break
            frame_count += 1
            byte_count += len(raw_frame)
        if reason == "endpoint":
            self._endpoint_discarded_frames += frame_count
        self._diagnose_discarded_frames(reason, frame_count, byte_count)
        return frame_count

    def _finish_endpoint(self, text):
        if not self._request_shutdown("endpoint"):
            return
        self._discard_queued_frames("endpoint")
        with self._capture_lock:
            if self._completion_sent:
                return
            self._completion_sent = True
        if self._endpoint_discarded_frames:
            self._status(
                "Utterance complete; microphone paused for TRON's response. "
                f"{self._endpoint_discarded_frames} queued frame(s) after the "
                "recognized sentence boundary were excluded."
            )
        else:
            self._status("Utterance complete; microphone paused for TRON's response.")
        self.on_utterance(text)

    def _finish_timeout(self):
        # The capture gate was closed before the worker reached an empty queue,
        # so every frame accepted before timeout has now been processed in order.
        try:
            result = json.loads(self.recognizer.FinalResult())
        except Exception as exc:
            self.error = exc
            self._stream_failed.set()
            self._status(f"Conversation finalization failed: {type(exc).__name__}: {exc}")
            self._request_shutdown("error")
            self._discard_queued_frames("error")
            return
        text = result.get("text", "").strip()
        voice_diagnostic(
            "follow-up-timeout-finalization",
            transcript=text,
            samples_16khz=self._samples_received,
            duration_seconds=self._samples_received / VOSK_RATE,
            pending_frames_processed=self._timeout_drained_frames,
            meaningful_text=bool(text) and not self._is_wake_only(text),
        )
        with self._capture_lock:
            if self._shutdown_mode != "timeout" or self._completion_sent:
                return
            self._shutdown_mode = "completed"
            self._completion_sent = True
        if text and not self._is_wake_only(text):
            self._status("Utterance complete; microphone paused for TRON's response.")
            self.on_utterance(text)
        else:
            self._status("Conversation ended after silence.")
            self.on_timeout()

    def _buffer_diagnostic_audio(self, audio_bytes):
        """Keep a bounded in-memory copy only for the opt-in A/B diagnostic."""
        if self._diagnostic_segment_audio is None:
            return
        max_bytes = MAX_DIAGNOSTIC_SEGMENT_SECONDS * VOSK_RATE * 2
        if len(self._diagnostic_segment_audio) + len(audio_bytes) > max_bytes:
            self._diagnostic_segment_audio = None
            self._diagnostic_segment_too_long = True
            return
        self._diagnostic_segment_audio.extend(audio_bytes)

    def _reset_diagnostic_segment(self):
        if self._diagnostic_comparison_enabled:
            self._diagnostic_segment_audio = bytearray()
        else:
            self._diagnostic_segment_audio = None
        self._diagnostic_segment_too_long = False

    def _schedule_diagnostic_comparison(self, production_transcript,
                                        production_sample_count):
        if not self._diagnostic_comparison_enabled:
            return
        if self._diagnostic_segment_too_long:
            voice_diagnostic(
                "follow-up-ab-comparison-skipped",
                reason=f"segment-exceeds-{MAX_DIAGNOSTIC_SEGMENT_SECONDS}-seconds",
            )
            return
        if not self._diagnostic_segment_audio:
            return
        if not self._diagnostic_comparison_lock.acquire(blocking=False):
            voice_diagnostic(
                "follow-up-ab-comparison-skipped",
                reason="previous-comparison-still-running",
            )
            return

        try:
            pcm = bytes(self._diagnostic_segment_audio)
            worker = threading.Thread(
                target=self._run_diagnostic_comparison,
                args=(pcm, production_transcript, production_sample_count),
                daemon=True,
            )
            worker.start()
        except Exception:
            self._diagnostic_comparison_lock.release()
            raise

    def _run_diagnostic_comparison(self, pcm, production_transcript,
                                   production_sample_count):
        try:
            recognizer = KaldiRecognizer(self.model, VOSK_RATE)
            if hasattr(recognizer, "SetWords"):
                recognizer.SetWords(True)
            endpoint_detected = recognizer.AcceptWaveform(pcm)
            result = json.loads(recognizer.FinalResult())
            samples = len(pcm) // 2
            voice_diagnostic(
                "follow-up-ab-comparison",
                input_rate_hz=VOSK_RATE,
                channels=1,
                pcm_format="mono_int16",
                sample_count=samples,
                byte_count=len(pcm),
                duration_seconds=samples / VOSK_RATE,
                production_sample_count=production_sample_count,
                sample_counts_match=(samples == production_sample_count),
                comparison_input="same-normalized-segment-as-live-recognizer",
                endpoint_detected=bool(endpoint_detected),
                production_transcript=production_transcript,
                final_transcript=result.get("text", "").strip(),
                word_timings=result.get("result"),
            )
        except Exception as exc:
            voice_diagnostic(
                "follow-up-ab-comparison-error",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            self._diagnostic_comparison_lock.release()

    def _monitor_stream(self):
        while not self._stopping.wait(0.1):
            if self._stream_failed.is_set():
                self._close_after_error()
                return
            if time.monotonic() - self._last_voice_time >= self.silence_timeout:
                if self._request_shutdown("timeout"):
                    self._status("Silence detected; finishing any captured speech.")
                return

    def _close_after_error(self):
        self._request_shutdown("error")
        self._discard_queued_frames("error")
        self._status("Microphone inactive; conversation stopped after an error.")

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
        was_active = self.active
        self._request_shutdown("cancel")
        discarded = self._discard_queued_frames("cancel")
        if was_active:
            if discarded:
                self._status(
                    "Microphone inactive; conversation listening stopped. "
                    f"{discarded} pending audio frame(s) were discarded on stop."
                )
            else:
                self._status("Microphone inactive; conversation listening stopped.")
        monitor = self._monitor_thread
        if monitor and monitor is not threading.current_thread():
            monitor.join(timeout=1)
        worker = self._audio_worker
        if worker and worker is not threading.current_thread():
            worker.join(timeout=1)
        self._audio_worker = None

class WhisperConversationListener:
    """One bounded follow-up using the same native capture as manual messages."""
    def __init__(self, on_utterance, on_timeout, *, language="en",
                 silence_timeout=12, status_callback=None):
        self.on_utterance = on_utterance
        self.on_timeout = on_timeout
        self.language = language
        self.silence_timeout = silence_timeout
        self.status_callback = status_callback or (lambda _message: None)
        self.device_name = "default microphone"
        self.active = False
        self._cancel = threading.Event()
        self._worker = None

    def start(self):
        if self.active:
            return self.device_name
        self._cancel.clear()
        self.active = True
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        return self.device_name

    def _run(self):
        from app.audio_input import record_voice_message
        from app.local_whisper import transcribe
        try:
            def calibrating(name):
                self.device_name = name
                self.status_callback(f"Microphone status: Checking {name}. Wait for Listening.")
            audio = record_voice_message(
                cancelled=self._cancel.is_set, on_calibrating=calibrating,
                on_ready=lambda: self.status_callback("Microphone status: Listening for your next message."),
                start_timeout=self.silence_timeout)
            if self._cancel.is_set():
                return
            if not len(audio):
                self.on_timeout()
                return
            self.status_callback("Microphone status: Off while transcribing your message.")
            text = transcribe(audio, language=self.language, name_hint=True).strip()
            if not self._cancel.is_set():
                if text:
                    self.on_utterance(text)
                else:
                    self.on_timeout()
        except Exception as exc:
            if not self._cancel.is_set():
                self.status_callback(f"Microphone error: {exc}")
        finally:
            self.active = False

    def stop(self):
        self._cancel.set()
        self.active = False
        worker = self._worker
        if worker is not None and worker is not threading.current_thread():
            worker.join(timeout=1)
