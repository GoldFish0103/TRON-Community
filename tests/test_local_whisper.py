import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from app import local_whisper

class LocalWhisperTests(unittest.TestCase):
    @patch("app.local_whisper.ready")
    @patch("app.local_whisper.subprocess.run")
    def test_local_command_and_temporary_audio_cleanup(self, run, ready):
        def fake_run(args, **kwargs):
            sample = Path(args[args.index("-f")+1])
            self.assertTrue(sample.is_file())
            self.assertEqual(args[args.index("-l")+1], "auto")
            self.assertIn("-ng", args)
            self.assertEqual(kwargs["timeout"], 90)
            run.sample = sample
            return type("Result", (), {"stdout":"Hello world"})()
        run.side_effect = fake_run
        self.assertEqual(local_whisper.transcribe(np.zeros(1600, dtype=np.int16)), "Hello world")
        self.assertFalse(run.sample.exists())

    @patch("app.local_whisper.ready")
    @patch("app.local_whisper.subprocess.run")
    def test_english_name_hint(self, run, ready):
        run.return_value.stdout = "Hey TRON"
        self.assertEqual(local_whisper.transcribe(np.zeros(1600,dtype=np.int16),
                          language="en", name_hint=True), "Hey TRON")
        args=run.call_args.args[0]
        self.assertEqual(args[args.index("-l")+1], "en")
        self.assertEqual(args[args.index("--prompt")+1], "TRON")

    @patch("app.local_whisper.ready")
    def test_empty_capture_does_not_load_model(self, ready):
        self.assertEqual(local_whisper.transcribe(np.empty(0, dtype=np.int16)), "")
        ready.assert_not_called()

if __name__=="__main__":
    unittest.main()
