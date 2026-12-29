import queue
import unittest
from unittest.mock import Mock, patch

from app.core.ai_provider import AIProvider
from app.interfaces.chat_window import TRONChat, _strip_wake_prefix, main


class FakeWidget:
    def __init__(self, text=""):
        self.options = {"text": text}
        self.state = None

    def configure(self, **kwargs):
        self.options.update(kwargs)
        if "state" in kwargs:
            self.state = kwargs["state"]

    def grid(self, **_kwargs):
        return None

    def grid_columnconfigure(self, *_args, **_kwargs):
        return None

    def bind(self, *_args):
        return None

    def focus_set(self):
        return None

    def insert(self, *_args):
        return None

    def see(self, *_args):
        return None

    def tag_configure(self, *_args, **_kwargs):
        return None


class FakeEntry:
    def __init__(self):
        self.value = ""

    def delete(self, *_args):
        self.value = ""

    def insert(self, _index, value):
        self.value = value

    def get(self):
        return self.value

    def focus_set(self):
        return None


class FakeRoot:
    def __init__(self):
        self.destroyed = False

    def destroy(self):
        self.destroyed = True

    def after(self, *_args):
        return None

    def title(self, *_args):
        return None

    def geometry(self, *_args):
        return None

    def minsize(self, *_args):
        return None

    def configure(self, **_kwargs):
        return None

    def grid_columnconfigure(self, *_args, **_kwargs):
        return None

    def grid_rowconfigure(self, *_args, **_kwargs):
        return None

    def protocol(self, *_args):
        return None


class FakeWakeListener:
    def __init__(self, device_name="Mock microphone", start_error=None):
        self.device_name = device_name
        self.start_error = start_error
        self.started = False
        self.stopped = False

    def start(self):
        if self.start_error:
            raise self.start_error
        self.started = True

    def stop(self):
        self.stopped = True


class InlineThread:
    def __init__(self, target, args=(), kwargs=None, **_options):
        self.target = target
        self.args = args
        self.kwargs = kwargs or {}

    def start(self):
        self.target(*self.args, **self.kwargs)


class ChatWakeTests(unittest.TestCase):
    def setUp(self):
        self.chat = TRONChat.__new__(TRONChat)
        self.chat.root = FakeRoot()
        self.chat.status = FakeWidget()
        self.chat.wake_button = FakeWidget("Hands-free: Off")
        self.chat.voice_button = FakeWidget()
        self.chat.send_button = FakeWidget()
        self.chat.entry = FakeEntry()
        self.chat.add_message = Mock()
        self.chat.busy = False
        self.chat.listening = False
        self.chat.voice_model = object()
        import threading
        self.chat._model_lock = threading.Lock()
        self.chat.wake_enabled = False
        self.chat.wake_listener = None
        self.chat.conversation_listener = None
        self.chat.conversation_active = False
        self.chat._pending_wake_listener = None
        self.chat._wake_start_in_progress = False
        self.chat._listener_start_thread = None
        self.chat._wake_generation = 0
        self.chat._wake_lock = threading.Lock()
        self.chat._ui_events = queue.Queue()
        self.chat._deferred_listener_events = []
        self.chat._closed = False
        self.chat.voice_state = "idle"
        self.chat._voice_origin = None
        self.chat._capture_generation = 0
        self.chat._voice_submission = False
        self.chat.spoken_replies = False
        self.chat._speech_cancel = threading.Event()
        self.chat.reply_mode_button = FakeWidget("Replies: Text only")

    def process_queued_events(self):
        # Run the dispatcher without scheduling another timer callback.
        with patch.object(self.chat.root, "after"):
            self.chat._drain_ui_events()

    def test_mode_choice_and_speech_does_not_listen_during_reply(self):
        self.chat._resume_listening = Mock()
        self.chat.toggle_reply_mode()
        self.assertTrue(self.chat.spoken_replies)
        with patch("app.local_tts.speak_text") as speak, patch(
                "app.interfaces.chat_window.threading.Thread", InlineThread):
            self.chat.finish_message("Hello.", None)
            self.assertTrue(self.chat.busy)
            self.assertEqual(self.chat.voice_state, "speaking")
            self.chat._resume_listening.assert_not_called()
            speak.assert_called_once()
            self.process_queued_events()
            self.assertFalse(self.chat.busy)
            self.chat._resume_listening.assert_called_once()
        self.chat.toggle_reply_mode()
        self.assertFalse(self.chat.spoken_replies)
        self.assertTrue(self.chat._speech_cancel.is_set())

    def test_wake_opt_in_starts_listener_and_explicit_stop_keeps_it_off(self):
        listener = FakeWakeListener()
        with patch("app.interfaces.chat_window.WakeListener", return_value=listener), \
                patch("app.interfaces.chat_window.threading.Thread", InlineThread):
            self.chat.toggle_wake_listening()
            self.process_queued_events()

            self.assertTrue(self.chat.wake_enabled)
            self.assertIs(self.chat.wake_listener, listener)
            self.assertEqual(self.chat.voice_state, "wake")
            self.assertIn("Mock microphone", self.chat.status.options["text"])
            self.assertEqual(self.chat.wake_button.options["text"], "Hands-free: On")

            self.chat.toggle_wake_listening()

        self.assertTrue(listener.stopped)
        self.assertFalse(self.chat.wake_enabled)
        self.assertEqual(self.chat.wake_button.options["text"], "Hands-free: Off")

    def test_desktop_initialization_requires_opt_in_to_listening(self):
        root = FakeRoot()
        listener = FakeWakeListener()
        with patch("app.interfaces.chat_window.tk.Label", side_effect=lambda *_a, **_k: FakeWidget()), \
                patch("app.interfaces.chat_window.tk.Frame", side_effect=lambda *_a, **_k: FakeWidget()), \
                patch("app.interfaces.chat_window.tk.Entry", side_effect=lambda *_a, **_k: FakeWidget()), \
                patch("app.interfaces.chat_window.tk.Button", side_effect=lambda *_a, **kw: FakeWidget(kw.get("text", ""))), \
                patch("app.interfaces.chat_window.scrolledtext.ScrolledText", side_effect=lambda *_a, **_k: FakeWidget()), \
                patch("app.interfaces.chat_window.MemoryManager"), \
                patch("app.interfaces.chat_window.os.path.isdir", return_value=True), \
                patch("app.interfaces.chat_window.Model", return_value=object()), \
                patch("app.interfaces.chat_window.WakeListener", return_value=listener), \
                patch("app.interfaces.chat_window.threading.Thread", InlineThread):
            initial = TRONChat(root, assistant=Mock(spec=AIProvider))
            self.assertFalse(initial.wake_enabled)
            self.assertFalse(listener.started)
            self.assertEqual(initial.wake_button.options["text"], "Hands-free: Off")
            chat = TRONChat(FakeRoot(), assistant=Mock(spec=AIProvider), start_listening=True)

        self.assertTrue(chat.wake_enabled)
        self.assertTrue(listener.started)
        self.assertEqual(chat.wake_button.options["text"], "Hands-free: On")

    def test_wake_activation_closes_stream_and_hands_buffer_to_transcriber(self):
        listener = FakeWakeListener()
        self.chat.wake_enabled = True
        self.chat.wake_listener = listener
        self.chat.voice_state = "wake"
        audio = [100, 200, 300]
        self.chat._transcribe_initial_request = Mock()
        command_audio = [300, 400]

        with patch("app.interfaces.chat_window.threading.Thread", InlineThread):
            self.chat._handle_wake_detected(
                self.chat._wake_generation, audio, True, command_audio
            )

        self.assertTrue(listener.stopped)
        self.assertIsNone(self.chat.wake_listener)
        self.assertEqual(self.chat.voice_state, "transcribing_initial")
        self.chat._transcribe_initial_request.assert_called_once_with(
            command_audio, self.chat._wake_generation
        )

    def test_wake_detected_while_starting_is_deferred_until_listener_ready(self):
        listener = FakeWakeListener()
        self.chat.wake_enabled = True
        self.chat.voice_state = "starting_wake"
        audio = [10, 20]
        self.chat._transcribe_initial_request = Mock()
        generation = self.chat._wake_generation
        command_audio = [30, 40]

        self.chat._handle_wake_detected(generation, audio, True, command_audio)
        self.assertEqual(len(self.chat._deferred_listener_events), 1)

        with patch("app.interfaces.chat_window.threading.Thread", InlineThread):
            self.chat._handle_listener_start_finished(
                generation, "wake", listener, None
            )

        self.chat._transcribe_initial_request.assert_called_once_with(
            command_audio, self.chat._wake_generation
        )
        self.assertTrue(listener.stopped)

    def test_incomplete_wake_buffer_prompts_for_command_instead_of_dropping_it(self):
        self.chat.wake_enabled = True
        self.chat.wake_listener = FakeWakeListener()
        self.chat.voice_state = "wake"
        self.chat._transcribe_initial_request = Mock()
        self.chat._start_conversation_listener = Mock()

        self.chat._handle_wake_detected(self.chat._wake_generation, [1, 2], False)

        self.chat._transcribe_initial_request.assert_not_called()
        self.chat._start_conversation_listener.assert_called_once_with()
        self.chat.add_message.assert_called_with(
            "TRON", "I heard my name, but couldn't safely separate a command "
            "from the wake phrase. Please say your request again."
        )

    def test_missing_or_invalid_timing_falls_back_to_repeat_prompt(self):
        self.chat.wake_enabled = True
        self.chat.wake_listener = FakeWakeListener()
        self.chat.voice_state = "wake"
        self.chat._transcribe_initial_request = Mock()
        self.chat._start_conversation_listener = Mock()

        # None is the listener's explicit signal that no safe timestamp mapping
        # or post-wake speech was available.
        self.chat._handle_wake_detected(
            self.chat._wake_generation, [1, 2, 3], True, None
        )

        self.chat._transcribe_initial_request.assert_not_called()
        self.chat._start_conversation_listener.assert_called_once_with()
        self.assertIn("request again", self.chat.status.options["text"].casefold())

    def test_duplicate_wake_event_emits_one_fallback_and_submits_no_command(self):
        self.chat.wake_enabled = True
        self.chat.wake_listener = FakeWakeListener()
        self.chat.voice_state = "wake"
        self.chat.send_message = Mock()
        self.chat._start_conversation_listener = Mock()
        generation = self.chat._wake_generation

        self.chat._handle_wake_detected(generation, [1, 2], False, None)
        # Simulate the same queued callback being delivered again.
        self.chat._handle_wake_detected(generation, [1, 2], False, None)

        self.chat.add_message.assert_called_once_with(
            "TRON",
            "I heard my name, but couldn't safely separate a command "
            "from the wake phrase. Please say your request again.",
        )
        self.chat.send_message.assert_not_called()
        self.chat._start_conversation_listener.assert_called_once_with()

    def test_status_shows_post_wake_command_capture_window(self):
        self.chat.wake_enabled = True
        self.chat.voice_state = "wake"

        self.chat._handle_listener_status(
            self.chat._wake_generation,
            "Wake phrase detected; listening briefly for the rest of your request.",
        )

        self.assertIn(
            "listening for the rest of your request",
            self.chat.status.options["text"],
        )

    def test_second_desktop_launch_does_not_create_another_listener_window(self):
        with patch(
            "app.interfaces.chat_window._acquire_single_instance_mutex",
            return_value=None,
        ), patch("app.interfaces.chat_window.tk.Tk") as create_root:
            main()

        create_root.assert_not_called()

    def test_initial_same_utterance_request_uses_existing_chat_flow(self):
        self.chat.wake_enabled = True
        self.chat.send_message = Mock()
        self.chat._resume_listening = Mock()

        self.chat._handle_initial_transcript(self.chat._wake_generation, "organize these files", None)

        self.assertTrue(self.chat.conversation_active)
        self.assertEqual(self.chat.entry.value, "organize these files")
        self.chat.send_message.assert_called_once_with()

    def test_wake_cleanup_leaves_partial_or_possessive_words_untouched(self):
        for transcript in (
            "it on",
            "that time",
            "he on what's the time",
            "TRON's time is valuable",
        ):
            with self.subTest(transcript=transcript):
                self.assertEqual(_strip_wake_prefix(transcript), transcript)

    def test_local_time_message_bypasses_ollama_and_uses_local_command(self):
        self.chat.entry.value = "What's the time?"
        self.chat.assistant = type("Assistant", (), {
            "history": [],
            "record_exchange": lambda self, user, reply: self.history.extend((
                {"role": "user", "content": user},
                {"role": "assistant", "content": reply},
            )),
        })()
        self.chat._resume_listening = Mock()

        with patch(
            "app.interfaces.chat_window.local_time_reply",
            return_value="It's 9:07 AM local time.",
        ) as local_time:
            self.chat.send_message()

        local_time.assert_called_once_with("What's the time?")
        self.chat.add_message.assert_has_calls([
            unittest.mock.call("You", "What's the time?"),
            unittest.mock.call("TRON", "It's 9:07 AM local time."),
        ])
        self.assertEqual(self.chat.assistant.history, [
            {"role": "user", "content": "What's the time?"},
            {"role": "assistant", "content": "It's 9:07 AM local time."},
        ])
        self.assertFalse(self.chat.busy)
        self.chat._resume_listening.assert_called_once_with()

    def test_voice_recognition_error_is_repaired_only_in_time_request_context(self):
        self.chat.entry.value = "oscar time"
        self.chat.assistant = type("Assistant", (), {
            "history": [],
            "record_exchange": lambda self, user, reply: self.history.extend((
                {"role": "user", "content": user},
                {"role": "assistant", "content": reply},
            )),
        })()
        self.chat._resume_listening = Mock()

        self.chat._send_voice_message()

        self.chat.add_message.assert_has_calls([
            unittest.mock.call("You", "oscar time"),
            unittest.mock.call("TRON", unittest.mock.ANY),
        ])
        self.assertIn("local time", self.chat.add_message.call_args_list[-1].args[1])
        self.assertFalse(self.chat._voice_submission)
        self.assertFalse(self.chat.busy)
        self.chat._resume_listening.assert_called_once_with()

    def test_empty_or_wake_only_initial_transcript_is_not_submitted(self):
        self.chat.wake_enabled = True
        self.chat.send_message = Mock()
        self.chat._start_conversation_listener = Mock()

        self.chat._handle_initial_transcript(self.chat._wake_generation, "", None)

        self.chat.send_message.assert_not_called()
        self.chat._start_conversation_listener.assert_called_once_with()
        self.assertIn("repeat", self.chat.status.options["text"].casefold())
        self.assertEqual(_strip_wake_prefix("Hey TRON!"), "")
        self.assertEqual(_strip_wake_prefix("Hey, TRON!"), "")
        self.assertEqual(
            _strip_wake_prefix("TRON, organize these files"),
            "organize these files",
        )

    def test_followup_utterance_is_sent_without_a_second_wake_phrase(self):
        self.chat.wake_enabled = True
        self.chat.conversation_active = True
        self.chat.conversation_listener = FakeWakeListener()
        self.chat.voice_state = "conversation"
        self.chat.send_message = Mock()
        self.chat._resume_listening = Mock()

        self.chat._handle_conversation_utterance(
            self.chat._wake_generation, "move screenshots into a folder"
        )

        self.assertEqual(self.chat.entry.value, "move screenshots into a folder")
        self.chat.send_message.assert_called_once_with()
        self.assertTrue(self.chat.conversation_active)

    def test_response_returns_to_wake_standby_not_followup(self):
        self.chat.wake_enabled = True
        self.chat.conversation_active = True
        self.chat._start_conversation_listener = Mock()
        self.chat._start_wake_listener = Mock()

        self.chat.finish_message("Done.", None)

        self.assertFalse(self.chat.conversation_active)
        self.chat._start_conversation_listener.assert_not_called()
        self.chat._start_wake_listener.assert_called_once_with()

    def test_recognized_command_uses_existing_send_message_flow(self):
        self.chat.send_message = Mock()
        self.chat._resume_listening = Mock()

        self.chat.finish_voice_input("What time is it?", None, "wake")

        self.assertEqual(self.chat.entry.value, "What time is it?")
        self.chat.send_message.assert_called_once_with()

    def test_wake_phrase_alone_is_not_sent_as_a_command(self):
        self.chat.send_message = Mock()
        self.chat._resume_listening = Mock()

        self.chat.finish_voice_input("Hey, TRON!", None, "wake")

        self.chat.send_message.assert_not_called()
        self.chat.add_message.assert_called_with(
            "TRON",
            "I heard the wake phrase, but not a command. Please say your "
            "command after 'Hey TRON'."
        )

    def test_speak_pauses_wake_capture_to_prevent_mic_conflict(self):
        listener = FakeWakeListener()
        self.chat.wake_enabled = True
        self.chat.wake_listener = listener
        self.chat.voice_state = "wake"
        self.chat.record_and_recognize = Mock()

        with patch("app.interfaces.chat_window.threading.Thread", InlineThread):
            self.chat.start_voice_input()

        self.assertTrue(listener.stopped)
        self.assertIsNone(self.chat.wake_listener)
        self.assertTrue(self.chat.listening)
        self.chat.record_and_recognize.assert_called_once_with("speak", 1)

    def test_speak_waits_until_automatic_microphone_start_finishes(self):
        self.chat.wake_enabled = True
        self.chat._wake_start_in_progress = True
        self.chat.record_and_recognize = Mock()

        self.chat.start_voice_input()

        self.chat.record_and_recognize.assert_not_called()
        self.assertFalse(self.chat.listening)
        self.assertIn("Microphone is starting", self.chat.status.options["text"])

    def test_text_submission_pauses_wake_capture_and_response_can_resume_it(self):
        listener = FakeWakeListener()
        self.chat.wake_enabled = True
        self.chat.wake_listener = listener
        self.chat.voice_state = "wake"
        self.chat.entry.value = "hello TRON"
        self.chat.process_message = Mock()

        with patch("app.interfaces.chat_window.threading.Thread", InlineThread):
            self.chat.send_message()

        self.assertTrue(listener.stopped)
        self.chat.process_message.assert_called_once_with("hello TRON")
        self.assertTrue(self.chat.busy)

        self.chat._start_wake_listener = Mock()
        self.chat.finish_message("reply", None)
        self.chat._start_wake_listener.assert_called_once_with()

    def test_command_capture_error_disables_wake_and_shows_failure(self):
        self.chat.wake_enabled = True
        self.chat.listening = True

        self.chat.finish_voice_input("", "RuntimeError: device busy", "wake")

        self.assertFalse(self.chat.wake_enabled)
        self.assertEqual(self.chat.wake_button.options["text"], "Hands-free: Off")
        self.assertIn("device busy", self.chat.status.options["text"])

    def test_start_error_disables_wake_without_retry(self):
        listener = FakeWakeListener(start_error=RuntimeError("device busy"))
        with patch("app.interfaces.chat_window.WakeListener", return_value=listener), \
                patch("app.interfaces.chat_window.threading.Thread", InlineThread):
            self.chat.toggle_wake_listening()
            self.process_queued_events()

        self.assertFalse(self.chat.wake_enabled)
        self.assertEqual(self.chat.wake_button.options["text"], "Hands-free: Off")
        self.assertIn("device busy", self.chat.status.options["text"])
        self.assertTrue(listener.stopped)

    def test_close_stops_current_listener_and_destroys_window(self):
        listener = FakeWakeListener()
        self.chat.wake_listener = listener
        self.chat.wake_enabled = True

        self.chat.close_window()

        self.assertTrue(listener.stopped)
        self.assertTrue(self.chat.root.destroyed)
        self.assertTrue(self.chat._closed)
        self.assertFalse(self.chat.wake_enabled)

    def test_conversation_timeout_returns_to_wake_waiting(self):
        listener = FakeWakeListener()
        self.chat.conversation_listener = listener
        self.chat.conversation_active = True
        self.chat.wake_enabled = True
        self.chat.voice_state = "conversation"
        self.chat._start_wake_listener = Mock()

        self.chat._handle_conversation_timeout(self.chat._wake_generation)

        self.assertTrue(listener.stopped)
        self.assertFalse(self.chat.conversation_active)
        self.chat._start_wake_listener.assert_called_once_with()

    def test_restart_after_stop_is_explicit(self):
        self.chat.wake_enabled = True
        self.chat._start_wake_listener = Mock()

        self.chat.toggle_wake_listening()
        self.assertFalse(self.chat.wake_enabled)
        self.chat._start_wake_listener.assert_not_called()

        self.chat.toggle_wake_listening()
        self.assertTrue(self.chat.wake_enabled)
        self.chat._start_wake_listener.assert_called_once_with()

    def test_close_stops_an_active_speak_recording(self):
        self.chat.listening = True

        with patch("app.interfaces.chat_window.sd.stop") as stop_capture:
            self.chat.close_window()

        stop_capture.assert_called_once_with()
        self.assertTrue(self.chat.root.destroyed)

    def test_worker_posts_ui_event_without_touching_widgets(self):
        initial_status = self.chat.status.options.get("text")

        self.chat._post_ui("message_finished", "reply", None)

        self.assertEqual(self.chat.status.options.get("text"), initial_status)
        self.assertEqual(self.chat._ui_events.qsize(), 1)


if __name__ == "__main__":
    unittest.main()
