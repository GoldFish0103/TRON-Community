import json
import unittest
from unittest.mock import Mock, patch
from urllib.error import URLError

from app.core.ai_provider import AIProvider
from app.core.ollama_provider import OllamaProvider
from app.interfaces.chat_window import TRONChat, main


class FakeResponse:
    def __init__(self, body):
        self.body = body

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def read(self):
        return self.body


class FakeRoot:
    def __init__(self):
        self.mainloop_called = False

    def title(self, *_args):
        pass

    def geometry(self, *_args):
        pass

    def minsize(self, *_args):
        pass

    def configure(self, **_kwargs):
        pass

    def grid_columnconfigure(self, *_args, **_kwargs):
        pass

    def grid_rowconfigure(self, *_args, **_kwargs):
        pass

    def protocol(self, *_args):
        pass

    def after(self, *_args):
        pass

    def destroy(self):
        pass

    def mainloop(self):
        self.mainloop_called = True


class ProviderBoundaryTests(unittest.TestCase):
    @patch("app.core.ollama_provider.MemoryManager")
    def test_ollama_implements_existing_provider_contract(self, memory_manager):
        provider = OllamaProvider()

        self.assertIsInstance(provider, AIProvider)
        self.assertEqual(provider.name, "ollama")
        self.assertEqual(provider.model, "qwen2.5:3b")
        self.assertTrue(provider.is_available())
        provider.record_exchange("local question", "local answer")
        self.assertEqual(provider.history[-2:], [
            {"role": "user", "content": "local question"},
            {"role": "assistant", "content": "local answer"},
        ])
        memory_manager.assert_called_once_with()

    @patch("app.core.ollama_provider.MemoryManager")
    @patch("app.core.ollama_provider.urlopen")
    def test_ollama_preserves_history_and_saved_memory_context(
        self, urlopen, memory_manager
    ):
        memory = memory_manager.return_value
        memory.list_memories.return_value = [
            {"id": 1, "content": "I prefer concise replies."}
        ]
        urlopen.return_value = FakeResponse(json.dumps({
            "message": {"content": "Hello."}
        }).encode("utf-8"))
        provider = OllamaProvider()
        provider.history.extend((
            {"role": "user", "content": "Previous question"},
            {"role": "assistant", "content": "Previous answer"},
        ))

        self.assertEqual(provider.generate_reply("New question"), "Hello.")

        request = urlopen.call_args.args[0]
        payload = json.loads(request.data.decode("utf-8"))
        self.assertEqual(payload["model"], "qwen2.5:3b")
        self.assertEqual(payload["stream"], False)
        self.assertIn("I prefer concise replies.", payload["messages"][0]["content"])
        self.assertEqual(payload["messages"][-3:], [
            {"role": "user", "content": "Previous question"},
            {"role": "assistant", "content": "Previous answer"},
            {"role": "user", "content": "New question"},
        ])
        self.assertEqual(provider.history[-2:], [
            {"role": "user", "content": "New question"},
            {"role": "assistant", "content": "Hello."},
        ])

    @patch.dict("os.environ", {"TRON_ASR_ENGINE": "whisper"})
    @patch("app.core.ollama_provider.MemoryManager")
    @patch("app.core.ollama_provider.urlopen")
    def test_whisper_session_releases_ollama_model_after_reply(self, urlopen, memory_manager):
        memory_manager.return_value.list_memories.return_value = []
        urlopen.return_value = FakeResponse(json.dumps({
            "message": {"content": "Hello."}
        }).encode("utf-8"))
        self.assertEqual(OllamaProvider().generate_reply("Hello"), "Hello.")
        payload = json.loads(urlopen.call_args.args[0].data)
        self.assertEqual(payload["keep_alive"], 0)

    @patch("app.core.ollama_provider.MemoryManager")
    @patch("app.core.ollama_provider.urlopen", side_effect=URLError("offline"))
    def test_ollama_connection_failure_stays_a_visible_reply_and_rolls_back_user(
        self, _urlopen, memory_manager
    ):
        memory_manager.return_value.list_memories.return_value = []
        provider = OllamaProvider()

        reply = provider.generate_reply("Hello")

        self.assertIn("can't reach Ollama", reply)
        self.assertEqual(len(provider.history), 1)

    @patch("app.interfaces.chat_window.tk.Label")
    @patch("app.interfaces.chat_window.tk.Frame")
    @patch("app.interfaces.chat_window.tk.Entry")
    @patch("app.interfaces.chat_window.tk.Button")
    @patch("app.interfaces.chat_window.scrolledtext.ScrolledText")
    @patch("app.interfaces.chat_window.MemoryManager")
    @patch("app.interfaces.chat_window.WakeListener")
    @patch("app.interfaces.chat_window.threading.Thread")
    def test_chat_accepts_an_injected_provider_without_constructing_ollama(
        self, thread, _wake_listener, _memory_manager, _chat, _button,
        _entry, _frame, _label
    ):
        fake_provider = Mock(spec=AIProvider)
        with patch("app.core.ollama_provider.OllamaProvider") as default_provider, \
                patch("app.interfaces.chat_window._acquire_single_instance_mutex"):
            chat = TRONChat(FakeRoot(), assistant=fake_provider)

        self.assertIs(chat.assistant, fake_provider)
        default_provider.assert_not_called()

    @patch("app.interfaces.chat_window.TRONChat")
    @patch("app.interfaces.chat_window.tk.Tk")
    @patch("app.core.ollama_provider.OllamaProvider")
    @patch("app.interfaces.chat_window._acquire_single_instance_mutex",
           return_value=(None, None))
    def test_desktop_composition_keeps_ollama_as_the_default_provider(
        self, _mutex, ollama_provider, tk_root, chat_class
    ):
        root = FakeRoot()
        tk_root.return_value = root

        main()

        ollama_provider.assert_called_once_with()
        chat_class.assert_called_once_with(root, assistant=ollama_provider.return_value, start_listening=False)
        self.assertTrue(root.mainloop_called)

    def test_worker_turns_injected_provider_exception_into_visible_reply_event(self):
        chat = TRONChat.__new__(TRONChat)
        chat.assistant = Mock(spec=AIProvider)
        chat.assistant.generate_reply.side_effect = RuntimeError("provider unavailable")
        chat.memory = Mock()
        chat.memory.suggest_memory.return_value = None
        chat._closed = False
        chat._ui_events = Mock()

        chat.process_message("Hello")

        chat._ui_events.put.assert_called_once_with((
            "message_finished",
            ("Sorry, something went wrong: RuntimeError: provider unavailable", None),
        ))


if __name__ == "__main__":
    unittest.main()
