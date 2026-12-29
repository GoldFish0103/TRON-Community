import io
import json
import os
import queue
import threading
import time
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import numpy as np

from app import wake_listener


class FakeRecognizer:
    def __init__(self, text="hey tron", raises=None, words=None, endpoint_after=1):
        self.text = text
        self.raises = raises
        self.words = words
        self.endpoint_after = endpoint_after
        self.calls = 0

    def AcceptWaveform(self, data):
        self.calls += 1
        if self.raises:
            raise self.raises
        return self.calls >= self.endpoint_after

    def Result(self):
        result = {"text": self.text}
        if self.words is not None:
            result["result"] = self.words
        return json.dumps(result)


class FakeStream:
    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.started = False
        self.stopped = False
        self.closed = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def close(self):
        self.closed = True


class WakeListenerTests(unittest.TestCase):
    def setUp(self):
        self.devices = [
            {"name": "Speakers", "max_input_channels": 0, "hostapi": 0,
             "default_samplerate": 16000},
            {"name": "Default Mic", "max_input_channels": 1, "hostapi": 0,
             "default_samplerate": 16000},
        ]
        self.host_apis = [{"name": "Windows WASAPI"}]

    def start_listener(self, recognizer):
        listener = wake_listener.WakeListener(
            model=object(), recognizer_factory=lambda model: recognizer,
            status_callback=Mock()
        )
        inventory = patch(
            "app.wake_listener._devices_and_host_apis",
            return_value=(self.devices, self.host_apis)
        )
        default = patch("app.wake_listener.sd.default")
        checker = patch("app.wake_listener.sd.check_input_settings")
        streams = patch("app.wake_listener.sd.RawInputStream", side_effect=FakeStream)
        inventory.start()
        default_mock = default.start()
        default_mock.device = [1, 0]
        checker.start()
        stream_factory = streams.start()
        self.addCleanup(inventory.stop)
        self.addCleanup(default.stop)
        self.addCleanup(checker.stop)
        self.addCleanup(streams.stop)
        listener.start()
        self.addCleanup(listener.stop)
        return listener, listener.stream

    def feed_one_frame(self, listener):
        audio = np.zeros((3200, listener.channels), dtype=np.int16).tobytes()
        result = listener._audio_callback(audio, 3200, None, None)
        deadline = time.monotonic() + 1
        while listener.recognizer.calls == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        return result

    def finish_wake_only_wait(self, listener):
        """Feed enough silent 200 ms blocks to expire the post-wake window."""
        deadline = time.monotonic() + 1
        while (listener._pending_wake is None and not listener.on_wake.called
               and time.monotonic() < deadline):
            time.sleep(0.005)
        frame = np.zeros((3200, 1), dtype=np.int16).tobytes()
        while not listener.on_wake.called and listener._pending_wake is not None:
            listener._process_audio_frame(frame)

    def test_detects_exact_wake_phrase(self):
        recognizer = FakeRecognizer("Hey, TRON!")
        listener, _ = self.start_listener(recognizer)
        woke = Mock()
        listener.on_wake = woke

        callback_result = self.feed_one_frame(listener)
        self.finish_wake_only_wait(listener)

        woke.assert_called_once()
        self.assertFalse(woke.call_args.args[1])
        self.assertIsNone(callback_result)
        self.assertTrue(listener._stopping.is_set())

    def test_detects_single_word_tron_wake_phrase(self):
        listener, _ = self.start_listener(FakeRecognizer("TRON"))
        woke = Mock()
        listener.on_wake = woke

        self.feed_one_frame(listener)
        self.finish_wake_only_wait(listener)

        woke.assert_called_once()
        self.assertFalse(woke.call_args.args[1])

    def test_wake_detection_preserves_the_full_voiced_utterance_buffer(self):
        listener, _ = self.start_listener(FakeRecognizer("hey tron"))
        voiced = np.full((3200, 1), 1600, dtype=np.int16)
        listener.on_wake = Mock()

        listener._audio_callback(voiced.tobytes(), 3200, None, None)
        deadline = time.monotonic() + 1
        while listener._pending_wake is None and not listener.on_wake.called and time.monotonic() < deadline:
            time.sleep(0.005)
        self.finish_wake_only_wait(listener)

        buffered_audio = listener.on_wake.call_args.args[0]
        np.testing.assert_array_equal(buffered_audio, voiced[:, 0])
        self.assertTrue(listener.on_wake.call_args.args[1])
        self.assertIsNone(listener.on_wake.call_args.args[2])

    def test_wake_word_timing_maps_to_buffer_with_preroll_and_preserves_command(self):
        words = [
            {"word": "hey", "start": 0.20, "end": 0.25, "conf": 0.86},
            {"word": "tron", "start": 0.26, "end": 0.35, "conf": 1.0},
        ]
        listener, _ = self.start_listener(
            FakeRecognizer("hey tron", words=words, endpoint_after=3)
        )
        listener.on_wake = Mock()

        # The recognizer sees a silent pre-roll frame plus the exact same
        # converted 16 kHz samples retained for handoff.
        listener._process_audio_frame(np.zeros((3200, 1), dtype=np.int16))
        listener._process_audio_frame(np.full((3200, 1), 1600, dtype=np.int16))
        listener._process_audio_frame(np.full((3200, 1), 1600, dtype=np.int16))
        self.assertFalse(listener.on_wake.called)
        for _ in range(6):
            listener._process_audio_frame(np.zeros((3200, 1), dtype=np.int16))

        listener.on_wake.assert_called_once()
        utterance, complete, command_audio = listener.on_wake.call_args.args
        self.assertTrue(complete)
        wake_end = round(0.35 * wake_listener.VOSK_RATE)
        overlap = round(
            wake_listener.WAKE_COMMAND_OVERLAP_SECONDS * wake_listener.VOSK_RATE
        )
        np.testing.assert_array_equal(
            command_audio[:len(utterance) - (wake_end - overlap)],
            utterance[wake_end - overlap:],
        )
        self.assertGreater(len(command_audio), 0)

    def test_wake_only_audio_does_not_produce_command_audio(self):
        words = [
            {"word": "hey", "start": 0.20, "end": 0.25},
            {"word": "tron", "start": 0.26, "end": 0.35},
        ]
        listener, _ = self.start_listener(
            FakeRecognizer("hey tron", words=words, endpoint_after=3)
        )
        listener.on_wake = Mock()

        listener._process_audio_frame(np.zeros((3200, 1), dtype=np.int16))
        listener._process_audio_frame(np.full((3200, 1), 1600, dtype=np.int16))
        listener._process_audio_frame(np.zeros((3200, 1), dtype=np.int16))
        self.finish_wake_only_wait(listener)

        listener.on_wake.assert_called_once()
        self.assertIsNone(listener.on_wake.call_args.args[2])

    def test_command_after_wake_recognizer_endpoint_is_handed_off_once(self):
        words = [
            {"word": "hey", "start": 0.05, "end": 0.12},
            {"word": "tron", "start": 0.13, "end": 0.25},
        ]
        listener, _ = self.start_listener(
            FakeRecognizer("hey tron", words=words, endpoint_after=3)
        )
        listener.on_wake = Mock()
        voiced = np.full((3200, 1), 1800, dtype=np.int16)
        silent = np.zeros((3200, 1), dtype=np.int16)

        diagnostic_output = io.StringIO()
        with patch.dict(os.environ, {"TRON_VOICE_DIAGNOSTICS": "1"}), \
                redirect_stdout(diagnostic_output):
            listener._process_audio_frame(silent)  # quiet pre-roll for adaptive VAD
            listener._process_audio_frame(voiced)
            listener._process_audio_frame(silent)  # Vosk finalizes the wake phrase.
            self.assertFalse(listener.on_wake.called)
            self.assertIsNotNone(listener._pending_wake)

            # A quiet command below the former fixed 250-RMS gate must still
            # be kept when it rises above the estimated room-noise floor.
            command = np.full((3200, 1), 120, dtype=np.int16)
            listener._process_audio_frame(command)
            for _ in range(5):
                listener._process_audio_frame(silent)

        listener.on_wake.assert_called_once()
        _, complete, command_audio = listener.on_wake.call_args.args
        self.assertTrue(complete)
        self.assertGreater(len(command_audio), 0)
        self.assertGreater(np.max(np.abs(command_audio)), 0)
        self.assertTrue(any(
            np.array_equal(command_audio[offset:offset + len(command)], command[:, 0])
            for offset in range(0, len(command_audio) - len(command) + 1)
        ))
        log = diagnostic_output.getvalue()
        self.assertIn("post-wake-window-start", log)
        self.assertIn("post-wake-window-end", log)
        self.assertIn('"exit_reason": "command-speech-ended"', log)
        self.assertIn('"voice_frames": 1', log)

    def test_same_segment_command_below_old_fixed_vad_threshold_is_kept(self):
        utterance = np.concatenate((
            np.zeros(3200, dtype=np.int16),
            np.full(1600, 1200, dtype=np.int16),
            np.full(3200, 120, dtype=np.int16),
        ))
        threshold, noise_rms = wake_listener._adaptive_voice_threshold(
            [np.zeros(3200, dtype=np.int16)]
        )

        command_audio = wake_listener._command_audio_after_wake(
            utterance, 4800, threshold
        )

        self.assertEqual(threshold, wake_listener.MIN_WAKE_VOICE_THRESHOLD)
        self.assertEqual(noise_rms, 0)
        self.assertIsNotNone(command_audio)
        self.assertIn(120, command_audio)

    def test_post_wake_window_times_out_even_if_no_audio_frames_arrive(self):
        listener, _ = self.start_listener(FakeRecognizer("not a wake phrase"))
        listener.on_wake = Mock()
        listener._wake_reported = True
        listener._pending_wake = {
            "utterance": np.zeros(1600, dtype=np.int16),
            "complete": True,
            "frames": [],
            "samples": 0,
            "first_voice_start": None,
            "last_voice_end": None,
            "frames_received": 0,
            "voice_frames": 0,
            "max_frame_rms": 0.0,
            "threshold": wake_listener.MIN_WAKE_VOICE_THRESHOLD,
            "noise_rms": 0.0,
            "started_at": time.monotonic() - wake_listener.POST_WAKE_COMMAND_WAIT_SECONDS - 0.1,
            "last_voice_at": None,
        }

        deadline = time.monotonic() + 1
        while not listener.on_wake.called and time.monotonic() < deadline:
            time.sleep(0.01)

        listener.on_wake.assert_called_once()
        self.assertIsNone(listener.on_wake.call_args.args[2])
        self.assertTrue(listener._stopping.is_set())

    def test_queued_post_wake_audio_is_processed_before_silence_finalizes(self):
        listener, _ = self.start_listener(FakeRecognizer("not a wake phrase"))
        listener.on_wake = Mock()

        class QueueWithPendingAudio:
            pending = True

            def empty(self):
                return not self.pending

        listener._audio_queue = QueueWithPendingAudio()
        listener._pending_wake = {
            "utterance": np.zeros(1600, dtype=np.int16),
            "complete": True,
            "frames": [],
            "samples": 0,
            "first_voice_start": None,
            "last_voice_end": None,
            "frames_received": 0,
            "voice_frames": 0,
            "max_frame_rms": 0.0,
            "threshold": wake_listener.MIN_WAKE_VOICE_THRESHOLD,
            "noise_rms": 0.0,
            "started_at": time.monotonic(),
            "last_voice_at": None,
        }

        voice = np.full(3200, 500, dtype=np.int16)
        silence = np.zeros(3200, dtype=np.int16)
        listener._process_post_wake_frame(voice)
        for _ in range(4):
            listener._process_post_wake_frame(silence)

        listener.on_wake.assert_not_called()
        listener._audio_queue.pending = False
        listener._process_post_wake_frame(silence)

        listener.on_wake.assert_called_once()
        self.assertIsNotNone(listener.on_wake.call_args.args[2])
        self.assertGreater(len(listener.on_wake.call_args.args[2]), 0)

    def test_inflight_frame_is_included_before_post_wake_completion(self):
        listener = wake_listener.WakeListener(
            model=object(), recognizer_factory=lambda model: FakeRecognizer("not a wake phrase"),
            status_callback=Mock(),
        )
        listener.sample_rate = wake_listener.VOSK_RATE
        listener.channels = 1
        listener.device_name = "Mock microphone"
        listener._audio_queue = queue.Queue()
        callback_finished = threading.Event()
        frame_dequeued = threading.Event()
        append_frame = threading.Event()
        monitor_checking_queue = threading.Event()
        allow_monitor_check = threading.Event()
        original_process = listener._process_post_wake_frame
        original_empty = listener._audio_queue.empty
        listener._audio_worker = threading.Thread(
            target=listener._process_audio_queue, daemon=True
        )
        listener._audio_worker.start()
        self.addCleanup(append_frame.set)
        self.addCleanup(allow_monitor_check.set)
        self.addCleanup(listener.stop)

        def on_wake(*args):
            callback_finished.set()

        listener.on_wake = Mock(side_effect=on_wake)
        previous_voice = np.full(3200, 500, dtype=np.int16)
        command_frame = np.full(3200, 1234, dtype=np.int16)
        listener._pending_wake = {
            "utterance": np.zeros(1600, dtype=np.int16),
            "complete": True,
            "frames": [previous_voice],
            "samples": len(previous_voice),
            "first_voice_start": 0,
            "last_voice_end": len(previous_voice),
            "frames_received": 1,
            "voice_frames": 1,
            "max_frame_rms": 500.0,
            "threshold": 60,
            "noise_rms": 0.0,
            "started_at": time.monotonic() - 1,
            "last_voice_at": time.monotonic(),
        }

        def pause_before_buffer_append(samples):
            frame_dequeued.set()
            self.assertTrue(append_frame.wait(2))
            original_process(samples)

        def gated_empty():
            monitor_checking_queue.set()
            self.assertTrue(allow_monitor_check.wait(2))
            return original_empty()

        listener._process_post_wake_frame = pause_before_buffer_append
        listener._audio_queue.empty = gated_empty
        listener._audio_callback(command_frame.tobytes(), 3200, None, None)
        self.assertTrue(frame_dequeued.wait(1), "audio worker did not dequeue the frame")

        # The frame is no longer queued, but the worker is deliberately held
        # before it can append the samples to the command buffer.
        listener._pending_wake["last_voice_at"] = time.monotonic() - 1
        monitor = threading.Thread(target=listener._monitor_stream, daemon=True)
        monitor.start()
        self.assertTrue(monitor_checking_queue.wait(1), "monitor did not reach its drain check")
        allow_monitor_check.set()
        # Taking the listener lock waits until this monitor decision finishes.
        with listener._lock:
            self.assertFalse(
                listener.on_wake.called,
                "monitor finalized while a dequeued audio frame was still in flight",
            )

        append_frame.set()
        self.assertTrue(listener._audio_idle.wait(1), "worker did not finish its in-flight frame")
        listener._pending_wake["last_voice_at"] = time.monotonic() - 1
        self.assertTrue(callback_finished.wait(1), "drained post-wake audio was not finalized")

        listener.on_wake.assert_called_once()
        command_audio = listener.on_wake.call_args.args[2]
        self.assertTrue(np.any(command_audio == 1234), "in-flight command samples were omitted")

    def test_same_segment_command_starting_within_confirmation_window_is_preserved(self):
        wake_end = int(0.5 * wake_listener.VOSK_RATE)
        audio = np.zeros(wake_listener.VOSK_RATE, dtype=np.int16)
        # Quiet onset begins 100 ms after the wake timing; louder speech follows
        # after the 150 ms confirmation boundary.
        audio[wake_end + 1600:wake_end + 2880] = 35
        audio[wake_end + 2880:wake_end + 8000] = 500
        threshold, _ = wake_listener._adaptive_voice_threshold([])

        command_audio = wake_listener._command_audio_after_wake(audio, wake_end, threshold)

        self.assertIsNotNone(command_audio)
        overlap = round(wake_listener.WAKE_COMMAND_OVERLAP_SECONDS * wake_listener.VOSK_RATE)
        onset_offset = overlap + 1600
        self.assertEqual(
            command_audio[onset_offset:onset_offset + 1280].tolist(), [35] * 1280
        )
        self.assertTrue(np.any(command_audio == 500))

    def test_quiet_wake_onset_longer_than_old_preroll_reaches_command_handoff(self):
        words = [
            {"word": "hey", "start": 0.65, "end": 0.78},
            {"word": "tron", "start": 0.79, "end": 0.90},
        ]
        listener, _ = self.start_listener(
            FakeRecognizer("hey tron", words=words, endpoint_after=6)
        )
        listener.on_wake = Mock()
        quiet_frames = [
            np.full(3200, value, dtype=np.int16) for value in (31, 32, 33, 34)
        ]
        later_loud = np.full(3200, 900, dtype=np.int16)
        command = np.full(3200, 1400, dtype=np.int16)
        expected_utterance = np.concatenate((*quiet_frames, later_loud, command))

        for frame in (*quiet_frames, later_loud, command):
            listener._process_audio_frame(frame)
        for _ in range(4):
            listener._process_audio_frame(np.zeros(3200, dtype=np.int16))

        listener.on_wake.assert_called_once()
        handed_utterance, complete, command_audio = listener.on_wake.call_args.args
        self.assertTrue(complete)
        np.testing.assert_array_equal(handed_utterance, expected_utterance)
        command_start = round((0.90 - wake_listener.WAKE_COMMAND_OVERLAP_SECONDS)
                              * wake_listener.VOSK_RATE)
        expected_command_audio = expected_utterance[command_start:]
        np.testing.assert_array_equal(
            command_audio[:len(expected_command_audio)], expected_command_audio
        )

    def test_short_command_ending_before_confirmation_gate_is_handed_off_exactly(self):
        wake_end = int(0.5 * wake_listener.VOSK_RATE)
        audio = np.zeros(wake_listener.VOSK_RATE, dtype=np.int16)
        # A short, voiced command starts 100 ms after the wake timing and ends
        # at 130 ms, entirely inside the old 150 ms confirmation interval.
        audio[wake_end + 1600:wake_end + 2080] = 1000

        command_audio = wake_listener._command_audio_after_wake(
            audio, wake_end, vad_threshold=60
        )

        start = wake_end - round(
            wake_listener.WAKE_COMMAND_OVERLAP_SECONDS * wake_listener.VOSK_RATE
        )
        self.assertIsNotNone(command_audio)
        np.testing.assert_array_equal(command_audio, audio[start:])

    def test_wake_phrase_only_never_becomes_command_audio(self):
        cases = (
            ("tron", [{"word": "tron", "start": 0.10, "end": 0.40}]),
            ("hey tron", [
                {"word": "hey", "start": 0.05, "end": 0.18},
                {"word": "tron", "start": 0.20, "end": 0.40},
            ]),
        )
        for phrase, words in cases:
            with self.subTest(phrase=phrase):
                listener, _ = self.start_listener(FakeRecognizer(
                    phrase, words=words, endpoint_after=3
                ))
                listener.on_wake = Mock()
                listener._process_audio_frame(np.full(3200, 1000, dtype=np.int16))
                listener._process_audio_frame(np.zeros(3200, dtype=np.int16))
                listener._process_audio_frame(np.zeros(3200, dtype=np.int16))
                self.finish_wake_only_wait(listener)

                listener.on_wake.assert_called_once()
                self.assertIsNone(listener.on_wake.call_args.args[2])

    def test_rolling_preroll_is_sample_bounded(self):
        listener = wake_listener.WakeListener(
            model=object(), recognizer_factory=lambda model: FakeRecognizer(),
            status_callback=Mock()
        )
        frame = np.full(3200, 11, dtype=np.int16)

        for _ in range(10):
            listener._append_pre_roll(frame)

        self.assertEqual(
            listener._pre_roll_samples, wake_listener.MAX_WAKE_PRE_ROLL_SAMPLES
        )
        self.assertEqual(sum(len(item) for item in listener._pre_roll),
                         wake_listener.MAX_WAKE_PRE_ROLL_SAMPLES)
        self.assertLessEqual(
            listener._pre_roll_samples,
            wake_listener.VOSK_RATE * wake_listener.WAKE_PRE_ROLL_SECONDS,
        )

    def test_quiet_onset_before_first_voiced_frame_is_retained(self):
        listener, _ = self.start_listener(FakeRecognizer("not a wake phrase"))
        listener.on_wake = Mock()
        quiet_onset = np.full(3200, 30, dtype=np.int16)
        voiced = np.full(3200, 1000, dtype=np.int16)
        silence = np.zeros(3200, dtype=np.int16)
        listener._pending_wake = {
            "utterance": np.zeros(1600, dtype=np.int16),
            "complete": True,
            "frames": [],
            "samples": 0,
            "first_voice_start": None,
            "last_voice_end": None,
            "frames_received": 0,
            "voice_frames": 0,
            "max_frame_rms": 0.0,
            "threshold": 60,
            "noise_rms": 0.0,
            "started_at": time.monotonic(),
            "last_voice_at": None,
        }

        listener._process_post_wake_frame(quiet_onset)
        listener._process_post_wake_frame(voiced)
        for _ in range(6):
            listener._process_post_wake_frame(silence)

        listener.on_wake.assert_called_once()
        command_audio = listener.on_wake.call_args.args[2]
        self.assertEqual(command_audio[:len(quiet_onset)].tolist(), [30] * len(quiet_onset))

    def test_wake_only_callback_is_emitted_once_even_if_completion_repeats(self):
        listener, _ = self.start_listener(FakeRecognizer("hey tron"))
        listener.on_wake = Mock()
        output = io.StringIO()
        with patch.dict(os.environ, {"TRON_VOICE_DIAGNOSTICS": "1"}), \
                redirect_stdout(output):
            self.feed_one_frame(listener)
            self.finish_wake_only_wait(listener)

        args = listener.on_wake.call_args.args
        listener._complete_wake(*args)
        listener._complete_wake(*args)
        listener.on_wake.assert_called_once()
        self.assertIsNone(listener.on_wake.call_args.args[2])
        self.assertIn('"exit_reason": "no-voice-activity-timeout"', output.getvalue())
        self.assertIn('"samples_received": 32000', output.getvalue())

    def test_missing_or_invalid_wake_word_timings_fail_closed(self):
        valid_base = {
            "text": "hey tron",
            "result": [
                {"word": "hey", "start": 0.2, "end": 0.3},
                {"word": "tron", "start": 0.31, "end": 0.45},
            ],
        }
        args = ("hey tron", 16000, 0, 16000)
        self.assertIsNone(wake_listener._wake_end_sample_in_utterance(
            {"text": "hey tron"}, *args
        ))
        invalid = dict(valid_base, result=[
            {"word": "hey", "start": 0.2, "end": 0.3},
            {"word": "tron", "start": 0.31, "end": 2.0},
        ])
        self.assertIsNone(wake_listener._wake_end_sample_in_utterance(
            invalid, *args
        ))
        invalid_word = dict(valid_base, result=[
            {"word": "hey", "start": 0.2, "end": 0.3},
            {"word": "on", "start": 0.31, "end": 0.45},
        ])
        self.assertIsNone(wake_listener._wake_end_sample_in_utterance(
            invalid_word, *args
        ))

    def test_ignores_non_matching_speech(self):
        recognizer = FakeRecognizer("hey there")
        listener, _ = self.start_listener(recognizer)
        woke = Mock()
        listener.on_wake = woke

        self.feed_one_frame(listener)

        woke.assert_not_called()

    def test_stop_closes_stream_and_is_safe_to_repeat(self):
        listener, stream = self.start_listener(FakeRecognizer())

        listener.stop()
        listener.stop()

        self.assertFalse(listener.active)
        self.assertTrue(stream.stopped)
        self.assertTrue(stream.closed)

    def test_recognizer_failure_aborts_and_closes_stream(self):
        listener, stream = self.start_listener(
            FakeRecognizer(raises=RuntimeError("recognizer failed"))
        )

        callback_result = self.feed_one_frame(listener)
        listener._monitor_stream()

        self.assertIsNone(callback_result)
        deadline = time.monotonic() + 1
        while listener.error is None and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertIsInstance(listener.error, RuntimeError)
        self.assertFalse(listener.active)
        self.assertTrue(stream.stopped)
        self.assertTrue(stream.closed)

    def test_stream_start_failure_closes_failed_stream_and_tries_next_device(self):
        second_device = {
            "name": "Fallback Mic", "max_input_channels": 1, "hostapi": 0,
            "default_samplerate": 16000,
        }
        streams_created = []

        class FailingStream(FakeStream):
            def start(self):
                super().start()
                raise RuntimeError("device could not start")

        def make_stream(**kwargs):
            stream_type = FailingStream if kwargs["device"] == 1 else FakeStream
            stream = stream_type(**kwargs)
            streams_created.append(stream)
            return stream

        listener = wake_listener.WakeListener(
            model=object(), recognizer_factory=lambda model: FakeRecognizer(),
            status_callback=Mock()
        )
        with patch(
            "app.wake_listener._devices_and_host_apis",
            return_value=(self.devices + [second_device], self.host_apis)
        ), patch("app.wake_listener.sd.default") as default, patch(
            "app.wake_listener.sd.check_input_settings"
        ), patch("app.wake_listener.sd.RawInputStream", side_effect=make_stream):
            default.device = [1, 0]
            listener.start()
            listener.stop()

        self.assertEqual(listener.device_name, "Fallback Mic")
        self.assertEqual(len(streams_created), 6)
        for failed_stream in streams_created[:-1]:
            self.assertTrue(failed_stream.stopped)
            self.assertTrue(failed_stream.closed)
        self.assertTrue(streams_created[-1].closed)

    def test_first_callback_during_stream_start_has_selected_format(self):
        recognizer = FakeRecognizer("not a wake phrase")
        listener = wake_listener.WakeListener(
            model=object(), recognizer_factory=lambda model: recognizer,
            status_callback=Mock()
        )

        class CallbackDuringStart(FakeStream):
            def start(stream_self):
                stream_self.started = True
                callback = stream_self.kwargs["callback"]
                callback(np.zeros((3200, 1), dtype=np.int16).tobytes(), 3200, None, None)

        with patch(
            "app.wake_listener._devices_and_host_apis",
            return_value=(self.devices, self.host_apis)
        ), patch("app.wake_listener.sd.default") as default, patch(
            "app.wake_listener.sd.check_input_settings"
        ), patch("app.wake_listener.sd.RawInputStream", side_effect=CallbackDuringStart):
            default.device = [1, 0]
            listener.start()

        self.addCleanup(listener.stop)
        deadline = time.monotonic() + 1
        while recognizer.calls == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertIsNone(listener.error)
        self.assertEqual(recognizer.calls, 1)
        self.assertEqual(listener.sample_rate, 16000)
        self.assertEqual(listener.channels, 1)

    def test_rejects_phrase_missing_from_model_vocabulary(self):
        model = Mock()
        model.vosk_model_find_word.side_effect = lambda word: -1 if word == "tron" else 1

        with self.assertRaisesRegex(
            wake_listener.WakeWordUnsupportedError, "tron"
        ):
            wake_listener.create_wake_recognizer(model)


if __name__ == "__main__":
    unittest.main()
