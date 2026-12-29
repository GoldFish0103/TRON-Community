import json
import os
import threading
import time
import unittest
from contextlib import redirect_stdout
from io import StringIO
from unittest.mock import Mock, patch

import numpy as np

from app import conversation_listener


class FakeRecognizer:
    def __init__(self, text="", endpoint=True, raises=None):
        self.text = text
        self.endpoint = endpoint
        self.raises = raises
        self.calls = 0
        self.received = []
        self.final_result_calls = 0
        self.final_text = text
        self.block_started = None
        self.block_release = None

    def AcceptWaveform(self, data):
        self.calls += 1
        self.received.append(bytes(data))
        if self.block_started is not None and self.calls == 1:
            self.block_started.set()
            self.block_release.wait(2)
        if self.raises:
            raise self.raises
        return self.endpoint

    def Result(self):
        return json.dumps({"text": self.text})

    def FinalResult(self):
        self.final_result_calls += 1
        return json.dumps({"text": self.final_text})


class FakeFinalRecognizer(FakeRecognizer):
    def __init__(self, text="diagnostic transcript", endpoint=False):
        super().__init__(text=text, endpoint=endpoint)
        self.final_result_calls = 0
        self.words_enabled = False
        self.finalized = threading.Event()

    def SetWords(self, enabled):
        self.words_enabled = enabled

    def FinalResult(self):
        self.final_result_calls += 1
        self.finalized.set()
        return json.dumps({"text": self.text})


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


class ConversationListenerTests(unittest.TestCase):
    def _direct_listener(self, recognizer):
        listener = conversation_listener.ConversationListener(
            model=object(), on_utterance=Mock(), on_timeout=Mock(),
            status_callback=Mock(),
            recognizer_factory=lambda _model, _rate: recognizer,
        )
        listener.sample_rate = 16000
        listener.channels = 1
        listener.device_name = "Mock microphone"
        return listener

    def test_opt_in_comparison_replays_identical_pcm_and_preserves_live_transcript(self):
        live = FakeRecognizer("production transcript")
        diagnostic = FakeFinalRecognizer("comparison transcript")
        pcm = np.array([1200, -800, 350, -40], dtype=np.int16).tobytes()
        output = StringIO()
        diagnostic_event = threading.Event()
        real_diagnostic = conversation_listener.voice_diagnostic

        def capture_diagnostic(stage, **details):
            real_diagnostic(stage, **details)
            if stage == "follow-up-ab-comparison":
                diagnostic_event.set()

        with patch.dict(os.environ, {"TRON_VOICE_DIAGNOSTICS": "1"}), \
                patch("app.conversation_listener.KaldiRecognizer", return_value=diagnostic) as comparison_factory, \
                patch("app.conversation_listener.voice_diagnostic", side_effect=capture_diagnostic), \
                redirect_stdout(output):
            listener = self._direct_listener(live)
            self.addCleanup(listener.stop)
            listener._process_audio_frame(pcm)
            self.assertTrue(diagnostic_event.wait(1))

        self.assertEqual(b"".join(live.received), pcm)
        self.assertEqual(diagnostic.received, [pcm])
        self.assertEqual(diagnostic.final_result_calls, 1)
        self.assertTrue(diagnostic.words_enabled)
        self.assertEqual(diagnostic.received, [b"".join(live.received)])
        comparison_factory.assert_called_once_with(
            listener.model, conversation_listener.VOSK_RATE
        )
        listener.on_utterance.assert_called_once_with("production transcript")
        diagnostics = output.getvalue()
        self.assertIn('"sample_count": 4', diagnostics)
        self.assertIn('"production_sample_count": 4', diagnostics)
        self.assertIn('"sample_counts_match": true', diagnostics)
        self.assertIn('"duration_seconds": 0.00025', diagnostics)
        self.assertIn('"production_transcript": "production transcript"', diagnostics)
        self.assertIn('"final_transcript": "comparison transcript"', diagnostics)
        self.assertNotIn(repr(pcm), diagnostics)

    def test_disabled_comparison_does_not_create_comparison_recognizer(self):
        live = FakeRecognizer("production transcript")
        pcm = np.array([1000, -1000], dtype=np.int16).tobytes()

        with patch.dict(os.environ, {}, clear=True), patch(
            "app.conversation_listener.KaldiRecognizer"
        ) as comparison_factory:
            listener = self._direct_listener(live)
            self.addCleanup(listener.stop)
            listener._process_audio_frame(pcm)

        comparison_factory.assert_not_called()
        self.assertIsNone(listener._diagnostic_segment_audio)
        listener.on_utterance.assert_called_once_with("production transcript")

    def test_comparison_does_not_write_audio_to_disk(self):
        live = FakeRecognizer("production transcript")
        diagnostic = FakeFinalRecognizer()
        pcm = np.array([4321, -1234], dtype=np.int16).tobytes()
        output = StringIO()
        diagnostic_event = threading.Event()
        real_diagnostic = conversation_listener.voice_diagnostic

        def capture_diagnostic(stage, **details):
            real_diagnostic(stage, **details)
            if stage == "follow-up-ab-comparison":
                diagnostic_event.set()

        with patch.dict(os.environ, {"TRON_VOICE_DIAGNOSTICS": "1"}), \
                patch("builtins.open") as open_file, \
                patch("app.conversation_listener.KaldiRecognizer", return_value=diagnostic), \
                patch("app.conversation_listener.voice_diagnostic", side_effect=capture_diagnostic), \
                redirect_stdout(output):
            listener = self._direct_listener(live)
            listener._process_audio_frame(pcm)
            self.assertTrue(diagnostic_event.wait(1))

        open_file.assert_not_called()
        self.assertNotIn(repr(pcm), output.getvalue())
        listener.stop()

    def start_listener(self, recognizer, silence_timeout=12):
        devices = [
            {"name": "Mic", "max_input_channels": 1, "hostapi": 0,
             "default_samplerate": 16000}
        ]
        listener = conversation_listener.ConversationListener(
            model=object(), on_utterance=Mock(), on_timeout=Mock(),
            silence_timeout=silence_timeout, status_callback=Mock(),
            recognizer_factory=lambda _model, _rate: recognizer
        )
        with patch(
            "app.conversation_listener._devices_and_host_apis",
            return_value=(devices, [{"name": "Windows WASAPI"}])
        ), patch("app.conversation_listener.sd.default") as default, patch(
            "app.conversation_listener.sd.check_input_settings"
        ), patch("app.conversation_listener.sd.RawInputStream", side_effect=FakeStream):
            default.device = [0, 0]
            listener.start()
        self.addCleanup(listener.stop)
        return listener, listener.stream

    def test_endpoint_delivers_one_nonempty_utterance_and_aborts_stream(self):
        listener, _ = self.start_listener(FakeRecognizer("put screenshots in a folder"))
        audio = np.full((3200, 1), 1000, dtype=np.int16).tobytes()

        result = listener._audio_callback(audio, 3200, None, None)

        deadline = time.monotonic() + 1
        while not listener.on_utterance.called and time.monotonic() < deadline:
            time.sleep(0.005)
        listener.on_utterance.assert_called_once_with("put screenshots in a folder")
        self.assertIsNone(result)
        self.assertTrue(listener._stopping.is_set())

    def test_empty_endpoint_does_not_submit_utterance(self):
        listener, _ = self.start_listener(FakeRecognizer(""))
        audio = np.zeros((3200, 1), dtype=np.int16).tobytes()

        result = listener._audio_callback(audio, 3200, None, None)

        deadline = time.monotonic() + 1
        while listener.recognizer.calls == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        listener.on_utterance.assert_not_called()
        self.assertIsNone(result)

    def test_silence_timeout_closes_stream_and_returns_to_waiting_callback(self):
        listener, stream = self.start_listener(FakeRecognizer(endpoint=False), 0.02)

        self.assertTrue(listener.on_timeout.call_count == 0)
        deadline = time.monotonic() + 1
        while listener.on_timeout.call_count == 0 and time.monotonic() < deadline:
            time.sleep(0.02)

        listener.on_timeout.assert_called_once_with()
        self.assertFalse(listener.active)
        self.assertTrue(stream.closed)

    def test_audio_callback_failure_closes_stream(self):
        listener, stream = self.start_listener(
            FakeRecognizer(raises=RuntimeError("decoder failure"))
        )
        invalid_audio = np.zeros((3200, 1), dtype=np.int16).tobytes()

        result = listener._audio_callback(invalid_audio, 1, None, None)
        deadline = time.monotonic() + 1
        while not stream.closed and time.monotonic() < deadline:
            time.sleep(0.02)

        self.assertIsNone(result)
        deadline = time.monotonic() + 1
        while listener.error is None and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertIsInstance(listener.error, RuntimeError)
        self.assertTrue(stream.closed)
        listener.on_utterance.assert_not_called()

    def test_first_callback_during_stream_start_has_selected_format(self):
        recognizer = FakeRecognizer("", endpoint=False)
        listener = conversation_listener.ConversationListener(
            model=object(), on_utterance=Mock(), on_timeout=Mock(),
            status_callback=Mock(),
            recognizer_factory=lambda _model, _rate: recognizer
        )

        class CallbackDuringStart(FakeStream):
            def start(stream_self):
                stream_self.started = True
                callback = stream_self.kwargs["callback"]
                callback(np.zeros((3200, 1), dtype=np.int16).tobytes(), 3200, None, None)

        devices = [{
            "name": "Mic", "max_input_channels": 1, "hostapi": 0,
            "default_samplerate": 16000
        }]
        with patch(
            "app.conversation_listener._devices_and_host_apis",
            return_value=(devices, [{"name": "Windows WASAPI"}])
        ), patch("app.conversation_listener.sd.default") as default, patch(
            "app.conversation_listener.sd.check_input_settings"
        ), patch(
            "app.conversation_listener.sd.RawInputStream",
            side_effect=CallbackDuringStart
        ):
            default.device = [0, 0]
            listener.start()

        self.addCleanup(listener.stop)
        deadline = time.monotonic() + 1
        while listener._frames_received == 0 and time.monotonic() < deadline:
            time.sleep(0.005)
        self.assertIsNone(listener.error)
        self.assertEqual(listener.sample_rate, 16000)
        self.assertEqual(listener.channels, 1)

    def test_endpoint_accounts_for_accepted_frames_without_merging_next_sentence(self):
        recognizer = FakeRecognizer("first request")
        listener, stream = self.start_listener(recognizer)
        first = np.full(3200, 1000, dtype=np.int16).tobytes()
        next_sentence = np.full(3200, 1200, dtype=np.int16).tobytes()

        # Hold the worker in its first accepted frame so the second callback is
        # deterministically queued before Vosk reports the endpoint.
        entered = threading.Event()
        release = threading.Event()
        recognizer.block_started = entered
        recognizer.block_release = release
        listener._audio_callback(first, 3200, None, None)
        self.assertTrue(entered.wait(1))
        listener._audio_callback(next_sentence, 3200, None, None)
        release.set()

        deadline = time.monotonic() + 1
        while not listener.on_utterance.called and time.monotonic() < deadline:
            time.sleep(0.005)
        listener.on_utterance.assert_called_once_with("first request")
        self.assertEqual(recognizer.received, [first])
        self.assertEqual(listener._endpoint_discarded_frames, 1)
        self.assertTrue(stream.closed)
        status_messages = [call.args[0] for call in listener.status_callback.call_args_list]
        self.assertTrue(any("1 queued frame(s)" in message for message in status_messages))

    def test_timeout_drains_pending_frames_and_finalizes_once(self):
        recognizer = FakeRecognizer("partial", endpoint=False)
        listener, stream = self.start_listener(recognizer)
        entered = threading.Event()
        release = threading.Event()
        recognizer.block_started = entered
        recognizer.block_release = release
        first = np.full(3200, 1000, dtype=np.int16).tobytes()
        pending = np.full(3200, 1500, dtype=np.int16).tobytes()

        listener._audio_callback(first, 3200, None, None)
        self.assertTrue(entered.wait(1))
        listener._audio_callback(pending, 3200, None, None)
        listener._request_shutdown("timeout")
        release.set()

        deadline = time.monotonic() + 1
        while (not listener.on_utterance.called and not listener.on_timeout.called
               and time.monotonic() < deadline):
            time.sleep(0.005)

        self.assertEqual(recognizer.received, [first, pending])
        self.assertEqual(recognizer.final_result_calls, 1)
        listener.on_utterance.assert_called_once_with("partial")
        listener.on_timeout.assert_not_called()
        self.assertTrue(stream.closed)

    def test_timeout_on_silence_or_wake_only_text_does_not_submit_command(self):
        for text in ("", "Hey TRON"):
            with self.subTest(text=text):
                recognizer = FakeRecognizer("", endpoint=False)
                recognizer.final_text = text
                listener, _ = self.start_listener(recognizer)
                silence = np.zeros(3200, dtype=np.int16).tobytes()
                listener._audio_callback(silence, 3200, None, None)
                listener._request_shutdown("timeout")

                deadline = time.monotonic() + 1
                while not listener.on_timeout.called and time.monotonic() < deadline:
                    time.sleep(0.005)

                listener.on_utterance.assert_not_called()
                listener.on_timeout.assert_called_once_with()
                self.assertEqual(recognizer.final_result_calls, 1)
                listener.stop()

    def test_endpoint_submission_is_exactly_once(self):
        listener = self._direct_listener(FakeRecognizer("one command"))
        self.addCleanup(listener.stop)
        audio = np.full(3200, 900, dtype=np.int16).tobytes()

        listener._process_audio_frame(audio)
        listener._process_audio_frame(audio)

        listener.on_utterance.assert_called_once_with("one command")

    def test_cancel_and_recognizer_error_stop_without_hanging_or_submitting(self):
        listener, stream = self.start_listener(FakeRecognizer("", endpoint=False))
        listener._audio_callback(np.zeros(3200, dtype=np.int16).tobytes(), 3200, None, None)
        listener.stop()
        self.assertTrue(stream.closed)
        self.assertFalse(listener.on_utterance.called)

        broken, broken_stream = self.start_listener(
            FakeRecognizer(raises=RuntimeError("decoder failed"))
        )
        broken._audio_callback(np.zeros(3200, dtype=np.int16).tobytes(), 3200, None, None)
        deadline = time.monotonic() + 1
        while broken.error is None and time.monotonic() < deadline:
            time.sleep(0.005)
        broken.stop()
        self.assertIsInstance(broken.error, RuntimeError)
        self.assertTrue(broken_stream.closed)
        broken.on_utterance.assert_not_called()

    def test_stop_has_a_bounded_wait_if_recognizer_is_blocked(self):
        recognizer = FakeRecognizer("", endpoint=False)
        entered = threading.Event()
        release = threading.Event()
        recognizer.block_started = entered
        recognizer.block_release = release
        listener, stream = self.start_listener(recognizer)
        listener._audio_callback(
            np.zeros(3200, dtype=np.int16).tobytes(), 3200, None, None
        )
        self.assertTrue(entered.wait(1))

        stopped = threading.Event()
        stopper = threading.Thread(target=lambda: (listener.stop(), stopped.set()))
        stopper.start()
        try:
            self.assertTrue(stopped.wait(1.5), "stop did not return within its bounded join")
        finally:
            release.set()
            stopper.join(timeout=1)

        self.assertFalse(stopper.is_alive())
        self.assertTrue(stream.closed)
        listener.on_utterance.assert_not_called()


if __name__ == "__main__":
    unittest.main()
