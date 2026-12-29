import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))
import asr_model_compare as compare


class FakeRecognizer:
    def __init__(self):
        self.audio = []
        self.final_calls = 0
        self.words_enabled = False

    def SetWords(self, enabled):
        self.words_enabled = enabled

    def AcceptWaveform(self, audio):
        self.audio.append(bytes(audio))
        return False

    def FinalResult(self):
        self.final_calls += 1
        return json.dumps({"text": "unhinted transcript", "result": []})


class AsrModelCompareTests(unittest.TestCase):
    @staticmethod
    def good_memory():
        return {
            "installed_gib": 32.0,
            "available_gib": 24.0,
            "memory_load_percent": 25,
        }

    def test_safety_abort_happens_before_capture_or_child_process(self):
        recorder = Mock()
        process_runner = Mock()
        output = []
        code = compare.run_harness(
            utterance_count=1,
            memory_reader=lambda: {
                "installed_gib": 7.85,
                "available_gib": 1.30,
                "memory_load_percent": 83,
            },
            audio_recorder=recorder,
            process_runner=process_runner,
            input_fn=Mock(),
            emit=output.append,
            model_paths=(
                ("small", TESTS_DIR),
                ("candidate", TESTS_DIR),
            ),
        )

        self.assertEqual(code, 2)
        recorder.assert_not_called()
        process_runner.assert_not_called()
        self.assertTrue(any("ABORT" in line for line in output))

    def test_worker_safety_abort_never_calls_model_loader(self):
        model_loader = Mock()
        recognizer_factory = Mock()
        result = compare.run_worker(
            "unused-model-path",
            b"\x01\x00",
            compare.DEFAULT_MIN_AVAILABLE_GIB,
            memory_reader=lambda: {
                "installed_gib": 7.85,
                "available_gib": 1.30,
                "memory_load_percent": 83,
            },
            model_loader=model_loader,
            recognizer_factory=recognizer_factory,
        )

        self.assertFalse(result["ok"])
        self.assertFalse(result["safety"]["safe"])
        model_loader.assert_not_called()
        recognizer_factory.assert_not_called()

    def test_worker_loads_only_after_safety_and_reports_unrestricted_transcript(self):
        events = []
        model = object()
        recognizer = FakeRecognizer()

        def memory_reader():
            events.append("safety")
            return self.good_memory()

        def model_loader(path):
            events.append(("load", path))
            return model

        def recognizer_factory(found_model, rate):
            events.append(("recognizer", found_model, rate))
            return recognizer

        pcm = np.array([11, -22, 333, 4444], dtype=np.int16).tobytes()
        result = compare.run_worker(
            "model-folder",
            pcm,
            compare.DEFAULT_MIN_AVAILABLE_GIB,
            memory_reader=memory_reader,
            model_loader=model_loader,
            recognizer_factory=recognizer_factory,
            working_set_reader=lambda: 123456,
        )

        self.assertTrue(result["ok"])
        self.assertEqual(events[0], "safety")
        self.assertEqual(events[1], ("load", "model-folder"))
        self.assertEqual(events[2], ("recognizer", model, compare.VOSK_RATE))
        self.assertEqual(b"".join(recognizer.audio), pcm)
        self.assertEqual(recognizer.final_calls, 1)
        self.assertTrue(recognizer.words_enabled)
        self.assertEqual(result["raw_transcript"], "unhinted transcript")
        self.assertEqual(result["sample_count"], 4)
        self.assertEqual(result["peak_working_set_bytes"], 123456)
        self.assertEqual(result["recognizer"], "unrestricted")

    def test_child_processes_are_sequential_and_receive_identical_memory_only_audio(self):
        audio = np.array([701, -802, 903, -1004], dtype=np.int16)
        expected_pcm = audio.tobytes()
        delivered = []
        model_order = []
        active_children = 0
        peak_active_children = 0

        def fake_run(command, **kwargs):
            nonlocal active_children, peak_active_children
            active_children += 1
            peak_active_children = max(peak_active_children, active_children)
            try:
                model_path = command[command.index("--model") + 1]
                model_order.append(model_path)
                delivered.append(bytes(kwargs["input"]))
                return subprocess.CompletedProcess(
                    command,
                    0,
                    json.dumps({
                        "ok": True,
                        "raw_transcript": f"result {len(model_order)}",
                    }).encode(),
                    b"",
                )
            finally:
                active_children -= 1

        output = []
        with patch("builtins.open") as open_file:
            code = compare.run_harness(
                utterance_count=1,
                seconds=6,
                memory_reader=self.good_memory,
                audio_recorder=lambda seconds: audio,
                process_runner=fake_run,
                input_fn=lambda _prompt: "CAPTURE",
                emit=output.append,
                stop_audio=Mock(),
                model_paths=(
                    ("small", compare.PROJECT_ROOT),
                    ("lgraph", TESTS_DIR),
                ),
            )

        self.assertEqual(code, 0)
        self.assertEqual(peak_active_children, 1)
        self.assertEqual(model_order, [str(compare.PROJECT_ROOT), str(TESTS_DIR)])
        self.assertEqual(delivered, [expected_pcm, expected_pcm])
        self.assertTrue(np.all(audio == 0))
        open_file.assert_not_called()
        self.assertNotIn(repr(expected_pcm), "\n".join(output))
        self.assertTrue(any('"raw_transcript": "result 1"' in line for line in output))

    def test_timeout_stops_before_next_model_and_clears_audio(self):
        audio = np.array([12, -34], dtype=np.int16)
        process_runner = Mock(
            side_effect=subprocess.TimeoutExpired(cmd="worker", timeout=180)
        )
        stop_audio = Mock()
        code = compare.run_harness(
            utterance_count=1,
            memory_reader=self.good_memory,
            audio_recorder=lambda seconds: audio,
            process_runner=process_runner,
            input_fn=lambda _prompt: "CAPTURE",
            emit=Mock(),
            stop_audio=stop_audio,
            model_paths=(("small", TESTS_DIR), ("lgraph", TESTS_DIR)),
        )

        self.assertEqual(code, 2)
        process_runner.assert_called_once()
        stop_audio.assert_called_once()
        self.assertTrue(np.all(audio == 0))

    def test_cancel_before_capture_does_not_touch_microphone_or_child(self):
        recorder = Mock()
        runner = Mock()
        code = compare.run_harness(
            utterance_count=1,
            memory_reader=self.good_memory,
            audio_recorder=recorder,
            process_runner=runner,
            input_fn=lambda _prompt: "cancel",
            emit=Mock(),
            model_paths=(("small", TESTS_DIR), ("lgraph", TESTS_DIR)),
        )
        self.assertEqual(code, 0)
        recorder.assert_not_called()
        runner.assert_not_called()


if __name__ == "__main__":
    unittest.main()
