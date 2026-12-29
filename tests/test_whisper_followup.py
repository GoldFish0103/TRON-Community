import unittest
from unittest.mock import Mock, patch
import numpy as np
from app.conversation_listener import WhisperConversationListener

class WhisperFollowupTests(unittest.TestCase):
    @patch("app.audio_input.record_voice_message")
    @patch("app.local_whisper.transcribe")
    def test_followup_transcribes_then_reports_once(self, transcribe, record):
        record.return_value=np.ones(80000,dtype=np.int16)
        transcribe.return_value="What time is it?"
        utterance,timeout=Mock(),Mock()
        listener=WhisperConversationListener(utterance,timeout)
        listener._run()
        utterance.assert_called_once_with("What time is it?")
        timeout.assert_not_called()
        self.assertFalse(listener.active)

    @patch("app.audio_input.record_voice_message")
    @patch("app.local_whisper.transcribe")
    def test_timeout_does_not_transcribe_noise(self, transcribe, record):
        record.return_value=np.empty(0,dtype=np.int16)
        utterance,timeout=Mock(),Mock()
        listener=WhisperConversationListener(utterance,timeout)
        listener._run()
        transcribe.assert_not_called()
        utterance.assert_not_called()
        timeout.assert_called_once()

if __name__=="__main__":
    unittest.main()
