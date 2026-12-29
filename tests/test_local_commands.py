import unittest
from datetime import datetime, timezone, timedelta

from app.core.local_commands import local_time_reply


class LocalCommandTests(unittest.TestCase):
    def test_time_query_uses_supplied_local_clock_without_llm(self):
        fixed_local_time = datetime(
            2026, 10, 22, 9, 7, tzinfo=timezone(timedelta(hours=5))
        )

        self.assertEqual(
            local_time_reply("What's the time?", now=fixed_local_time),
            "It's 9:07 AM local time.",
        )

    def test_time_query_accepts_recognized_variants_and_wake_prefix(self):
        now = datetime(2026, 10, 22, 16, 5)
        expected = "It's 4:05 PM local time."

        for phrase in (
            "what time is it",
            "tell me the time",
            "Hey TRON, what's the time now?",
            "Hey Tron, what time is today?",
            "Hey Tron, what time is it today?",
            "Hey Tron, what's the time today?",
            "And what's the time?",
        ):
            with self.subTest(phrase=phrase):
                self.assertEqual(local_time_reply(phrase, now=now), expected)

    def test_time_query_accepts_contextual_voice_transcription_error(self):
        now = datetime(2026, 10, 22, 16, 5)

        for transcript in ("oscar time", "monster time"):
            with self.subTest(transcript=transcript):
                self.assertEqual(
                    local_time_reply(transcript, now=now, allow_asr_repair=True),
                    "It's 4:05 PM local time.",
                )
        # The repair is limited to voice-recognition input and the short
        # question-shaped form; it is not a global text substitution.
        self.assertIsNone(local_time_reply("oscar time", now=now))
        self.assertIsNone(local_time_reply("monster time", now=now))
        self.assertIsNone(local_time_reply(
            "oscar time at the awards", now=now, allow_asr_repair=True
        ))

    def test_date_queries_use_local_clock_and_followup(self):
        now = datetime(2026, 12, 28, 6, 2)
        for query in ("What's the date?", "And what's the date?", "Hey TRON, what day is it today?"):
            self.assertEqual(local_time_reply(query, now=now), "Today is Monday, December 28, 2026.")
        self.assertEqual(local_time_reply("And boss the date.", now=now, allow_asr_repair=True),
                         "Today is Monday, December 28, 2026.")
        self.assertIsNone(local_time_reply("boss the date", now=now))
        self.assertEqual(local_time_reply("What's that day today?", now=now, allow_asr_repair=True),
                         "Today is Monday, December 28, 2026.")
        self.assertIsNone(local_time_reply("what is the date of the meeting", now=now))

    def test_unrelated_or_uncertain_text_is_not_guessed_as_time_query(self):
        for phrase in (
            "that time", "it on", "he on what's the time", "time spent",
            "dinner time", "oscar time at the awards",
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNone(local_time_reply(phrase))


if __name__ == "__main__":
    unittest.main()
