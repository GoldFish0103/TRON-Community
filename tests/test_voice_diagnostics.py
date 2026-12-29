import io
import os
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from app.voice_diagnostics import voice_diagnostic


class VoiceDiagnosticTests(unittest.TestCase):
    def test_diagnostics_are_off_by_default(self):
        output = io.StringIO()
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(output):
            voice_diagnostic("command", final_transcript="private words")
        self.assertEqual(output.getvalue(), "")

    def test_explicit_diagnostic_mode_prints_to_console_only(self):
        output = io.StringIO()
        with patch.dict(os.environ, {"TRON_VOICE_DIAGNOSTICS": "1"}), redirect_stdout(output):
            voice_diagnostic("command", final_transcript="private words", duration_seconds=1.2)
        self.assertIn("private words", output.getvalue())
        self.assertIn("1.2", output.getvalue())


if __name__ == "__main__":
    unittest.main()
