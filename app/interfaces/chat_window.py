
import tkinter as tk
from tkinter import scrolledtext, messagebox
import ctypes
import threading
import json
import os
import queue
import re

import sounddevice as sd
from vosk import Model, KaldiRecognizer

from app.audio_input import record_voice_message, transcribe_vosk
from app.conversation_listener import ConversationListener, WhisperConversationListener
from app.wake_listener import WakeListener
from app.core.ai_provider import AIProvider
from app.core.local_commands import local_time_reply
from app.memory.memory_manager import MemoryManager
from app.voice_diagnostics import voice_diagnostic


VOSK_RATE = 16000
MODEL_PATH = r"models\vosk-model-small-en-us-0.15"
CONVERSATION_SILENCE_TIMEOUT = 12
WAKE_PREFIX_PATTERN = re.compile(
    r"^(?:hey[\s,.;:!?-]+)?tron\b(?!['’]s\b)[\s,.;:!?-]*", re.IGNORECASE
)


def _strip_wake_prefix(text):
    """Remove only the explicitly supported wake phrase from a transcript."""
    return WAKE_PREFIX_PATTERN.sub("", text.strip(), count=1).strip()


def _acquire_single_instance_mutex():
    """Keep two desktop launches from opening separate wake listeners."""
    if os.name != "nt":
        return (None, None)

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_mutex = kernel32.CreateMutexW
    create_mutex.argtypes = (ctypes.c_void_p, ctypes.c_bool, ctypes.c_wchar_p)
    create_mutex.restype = ctypes.c_void_p
    ctypes.set_last_error(0)
    handle = create_mutex(None, False, "Local\\TRON.Desktop.Singleton")
    error = ctypes.get_last_error()
    if not handle:
        raise ctypes.WinError(error)
    if error == 183:  # ERROR_ALREADY_EXISTS
        kernel32.CloseHandle(handle)
        return None
    return kernel32, handle


class TRONChat:
    def __init__(self, root, assistant: AIProvider, *, start_listening=False):
        self.root = root
        self.root.title("TRON Personal Assistant")
        self.root.geometry("1000x650")
        self.root.minsize(740, 460)
        self.root.configure(bg="#0b111a")

        self.assistant = assistant
        self.memory = MemoryManager()
        self.busy = False
        self.listening = False
        self.voice_model = None
        self._model_lock = threading.Lock()
        self.wake_enabled = start_listening
        self.wake_listener = None
        self.conversation_listener = None
        self.conversation_active = False
        self._pending_wake_listener = None
        self._wake_start_in_progress = False
        self._listener_start_thread = None
        self._wake_generation = 0
        self._wake_lock = threading.Lock()
        self._ui_events = queue.Queue()
        self._deferred_listener_events = []
        self._closed = False
        self.voice_state = "idle"
        self._voice_origin = None
        self._capture_generation = 0
        self._voice_submission = False
        self.spoken_replies = False
        self.voice_language = "en"
        self._speech_cancel = threading.Event()

        # Visual layer only; existing chat, voice and model callbacks are unchanged.
        bg, panel, card = "#0b111a", "#111b28", "#152130"
        stroke, muted, ink, accent = "#263747", "#a0b2c5", "#e7eff6", "#63dce8"
        root.grid_columnconfigure(1, weight=1)
        root.grid_rowconfigure(2, weight=1)

        sidebar = tk.Frame(root, bg=panel, padx=18, pady=22)
        sidebar.grid(row=0, column=0, rowspan=5, sticky="nsw")
        sidebar.grid_columnconfigure(0, weight=1)
        tk.Label(sidebar, text="TRON", font=("Segoe UI", 24, "bold"),
                 fg=accent, bg=panel, anchor="w").grid(row=0, column=0, sticky="ew")
        tk.Label(sidebar, text="Personal assistant", font=("Segoe UI", 8, "bold"),
                 fg=muted, bg=panel, anchor="w").grid(row=1, column=0, sticky="ew", pady=(4, 32))
        tk.Label(sidebar, text="CHAT", font=("Segoe UI", 9, "bold"),
                 fg=muted, bg=panel, anchor="w").grid(row=2, column=0, sticky="ew", pady=(0, 8))
        tk.Label(sidebar, text="  Conversation", font=("Segoe UI", 11, "bold"),
                 fg=ink, bg=card, anchor="w", padx=7, pady=12).grid(row=3, column=0, sticky="ew")
        tk.Button(sidebar, text="  Saved memories", command=self.show_memories,
                  anchor="w", font=("Segoe UI", 11), fg=ink, bg=panel,
                  activebackground=card, activeforeground=accent,
                  relief=tk.FLAT, bd=0, padx=7, pady=10, cursor="hand2").grid(
                      row=4, column=0, sticky="ew", pady=(4, 0))
        tk.Label(sidebar, text="VOICE", font=("Segoe UI", 9, "bold"),
                 fg=muted, bg=panel, anchor="w").grid(row=5, column=0, sticky="ew", pady=(30, 8))
        self.wake_button = tk.Button(
            sidebar, text="Hands-free: On" if start_listening else "Hands-free: Off",
            command=self.toggle_wake_listening, anchor="w", bg=card, fg=ink,
            activebackground="#2d5269", activeforeground=ink, relief=tk.FLAT,
            bd=0, font=("Segoe UI", 10), padx=10, pady=10, cursor="hand2")
        self.wake_button.grid(row=6, column=0, sticky="ew")
        tk.Label(sidebar, text="When enabled, say\n'Hey TRON' to talk.", font=("Segoe UI", 10),
                 fg=muted, bg=panel, anchor="w", justify="left").grid(
                     row=7, column=0, sticky="ew", pady=(8, 0))

        self.reply_mode_button = tk.Button(
            sidebar, text="Replies: Text only", command=self.toggle_reply_mode,
            anchor="w", bg=card, fg=ink, activebackground="#2d5269",
            relief=tk.FLAT, bd=0, font=("Segoe UI", 10), padx=10, pady=10)
        self.reply_mode_button.grid(row=8, column=0, sticky="ew", pady=(16, 0))

        self.voice_language_button = tk.Button(
            sidebar, text="Voice: English", command=self.toggle_voice_language,
            anchor="w", bg=card, fg=ink, activebackground="#2d5269",
            relief=tk.FLAT, bd=0, font=("Segoe UI", 10), padx=10, pady=8)
        self.voice_language_button.grid(row=9, column=0, sticky="ew", pady=(8, 0))

        header = tk.Frame(root, bg=bg)
        header.grid(row=0, column=1, sticky="ew", padx=28, pady=(24, 0))
        header.grid_columnconfigure(0, weight=1)
        tk.Label(header, text="Conversation", font=("Segoe UI", 22, "bold"),
                 fg=ink, bg=bg, anchor="w").grid(row=0, column=0, sticky="ew")
        tk.Label(header, text="LOCAL AI", font=("Segoe UI", 9, "bold"),
                 fg=accent, bg=card, padx=13, pady=7).grid(row=0, column=1)
        tk.Label(root, text="How can I help?",
                 font=("Segoe UI", 11), fg=muted, bg=bg, anchor="w").grid(
                     row=1, column=1, sticky="ew", padx=28, pady=(4, 18))

        self.chat = scrolledtext.ScrolledText(
            root, wrap=tk.WORD, font=("Segoe UI", 11), bg=panel, fg=ink,
            insertbackground=ink, selectbackground="#24566b", selectforeground=ink,
            relief=tk.FLAT, bd=0, padx=22, pady=20, state=tk.DISABLED,
            highlightthickness=1, highlightbackground=stroke
        )
        self.chat.grid(row=2, column=1, sticky="nsew", padx=28, pady=(0, 8))
        self.chat.tag_configure("tron_label", foreground=accent, font=("Segoe UI", 10, "bold"),
                                spacing1=10, spacing3=5, lmargin1=4, lmargin2=4)
        self.chat.tag_configure("user_label", foreground="#9bb6ed", font=("Segoe UI", 10, "bold"),
                                justify="right", spacing1=10, spacing3=5,
                                lmargin1=55, lmargin2=55, rmargin=4)
        self.chat.tag_configure("tron_body", foreground=ink, justify="left",
                                lmargin1=4, lmargin2=4, rmargin=55, spacing3=10)
        self.chat.tag_configure("user_body", foreground=ink, justify="right",
                                lmargin1=55, lmargin2=55, rmargin=4, spacing3=10)
        self.status = tk.Label(root, text="Ready", anchor="w", font=("Segoe UI", 9),
                               fg=accent, bg=bg, wraplength=560, justify="left")
        self.status.grid(row=3, column=1, sticky="ew", padx=30, pady=(6, 4))

        bottom = tk.Frame(root, bg=card, padx=12, pady=12,
                          highlightthickness=1, highlightbackground=stroke)
        bottom.grid(row=4, column=1, sticky="ew", padx=28, pady=(6, 24))
        bottom.grid_columnconfigure(0, weight=1)
        tk.Label(bottom, text="YOUR MESSAGE", font=("Segoe UI", 9, "bold"),
                 fg=muted, bg=card, anchor="w").grid(row=0, column=0, columnspan=3, sticky="ew", pady=(0, 7))
        self.entry = tk.Entry(bottom, font=("Segoe UI", 12), bg=panel, fg=ink,
                              insertbackground=accent, relief=tk.FLAT, highlightthickness=1,
                              highlightbackground=stroke, highlightcolor=accent)
        self.entry.grid(row=1, column=0, sticky="ew", ipady=10, padx=(0, 8))
        self.entry.bind("<Return>", self.send_message)
        self.send_button = tk.Button(
            bottom, text="Send", command=self.send_message, bg=accent, fg="#08131b",
            activebackground="#9beaf1", activeforeground="#08131b", relief=tk.FLAT, bd=0,
            font=("Segoe UI", 10, "bold"), padx=18, pady=10, cursor="hand2")
        self.send_button.grid(row=1, column=2, sticky="e", padx=(8, 0))
        self.voice_button = tk.Button(
            bottom, text="Voice message", command=self.start_voice_input, bg="#20374b",
            fg=ink, activebackground="#2d5269", activeforeground=ink, relief=tk.FLAT,
            bd=0, font=("Segoe UI", 10), padx=14, pady=8, cursor="hand2")
        self.voice_button.grid(row=1, column=1, sticky="e")

        self.root.protocol("WM_DELETE_WINDOW", self.close_window)
        self._set_status("Starting local microphone listening..." if start_listening else "Microphone off. Turn on hands-free to use the wake word.")
        self.root.after(75, self._drain_ui_events)

        self.entry.focus_set()
        self.add_message(
            "TRON", "Hello! Type a message or use Voice message. I am here to help."
        )
        if start_listening:
            self._start_wake_listener()

    def add_message(self, speaker, message):
        self.chat.configure(state=tk.NORMAL)
        role = "user" if speaker.casefold() == "you" else "tron"
        self.chat.insert(tk.END, f"{speaker.upper()}\n", f"{role}_label")
        self.chat.insert(tk.END, f"{message}\n\n", f"{role}_body")
        self.chat.see(tk.END)
        self.chat.configure(state=tk.DISABLED)

    def start_voice_input(self):
        if self.busy or self.listening or self._closed:
            return
        if self._wake_start_in_progress:
            self._set_status("Microphone is starting; wait briefly before recording a voice message.")
            return

        self._pause_audio_listeners()
        self.listening = True
        self.voice_state = "speak"
        self._voice_origin = "speak"
        self._capture_generation += 1
        capture_generation = self._capture_generation
        self.voice_button.configure(state=tk.DISABLED)
        self._set_status("Microphone active — listening for 6 seconds. Speak now.")

        threading.Thread(
            target=self.record_and_recognize,
            args=("speak", capture_generation),
            daemon=True
        ).start()

    def record_and_recognize(self, origin="speak", capture_generation=None):
        try:
            if self._closed:
                return
            def cancelled():
                return self._closed or (capture_generation is not None and
                                        capture_generation != self._capture_generation)

            audio_16k = record_voice_message(
                cancelled=cancelled,
                on_calibrating=lambda name: self._post_ui(
                    "capture_status", capture_generation,
                    f"Checking {name}. Stay quiet until Listening."),
                on_ready=lambda: self._post_ui("capture_status", capture_generation,
                                               "Listening. Speak naturally; pause when finished.")
            )
            if cancelled():
                return
            if not len(audio_16k):
                self._post_ui("voice_finished", "", None, origin, capture_generation)
                return
            self._post_ui("capture_status", capture_generation, "Transcribing...")
            if os.environ.get("TRON_ASR_ENGINE", "vosk").casefold() == "whisper":
                from app.local_whisper import transcribe
                result = {"text": transcribe(audio_16k, language=self.voice_language,
                                             name_hint=True), "result": []}
            else:
                voice_model = self._get_voice_model()
                if cancelled():
                    return
                recognizer = KaldiRecognizer(voice_model, VOSK_RATE)
                if hasattr(recognizer, "SetWords"):
                    recognizer.SetWords(True)
                result = transcribe_vosk(audio_16k, recognizer)
            if cancelled():
                return
            recognized_text = result.get("text", "").strip()
            voice_diagnostic(
                "speak-button-transcript",
                input_rate_hz=VOSK_RATE,
                channels=1,
                samples_16khz=len(audio_16k),
                duration_seconds=len(audio_16k) / VOSK_RATE,
                final_transcript=recognized_text,
                word_timings=result.get("result"),
            )

            self._post_ui(
                "voice_finished", recognized_text, None, origin, capture_generation
            )

        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            self._post_ui(
                "voice_finished", "", error, origin, capture_generation
            )

    def finish_voice_input(self, recognized_text, error, origin="speak",
                           capture_generation=None):
        if (capture_generation is not None
                and capture_generation != self._capture_generation):
            return
        self.listening = False
        self.voice_state = "idle"
        self._voice_origin = None
        self.voice_button.configure(state=tk.NORMAL if not self.busy else tk.DISABLED)

        if error:
            self._deferred_listener_events.clear()
            self._disable_wake_after_error()
            self._set_status(f"Microphone failed: {error}")
            self.add_message("TRON", f"Voice input failed: {error}")
        elif recognized_text:
            normalized = re.sub(r"[^a-z0-9 ]", " ", recognized_text.casefold())
            normalized = " ".join(normalized.split())
            if normalized == "hey tron":
                self.add_message(
                    "TRON",
                    "I heard the wake phrase, but not a command. Please say your "
                    "command after 'Hey TRON'."
                )
                self._resume_listening()
                return
            self.entry.delete(0, tk.END)
            self.entry.insert(0, recognized_text)
            self._send_voice_message()
            if not self.busy:
                self._resume_listening()
        else:
            self.add_message(
                "TRON", "I didn't recognize any speech. Please try again."
            )
            self._resume_listening()

    def toggle_wake_listening(self):
        """Stop listening now, or explicitly restart it after a stop/error."""
        if self._closed:
            return
        if self.wake_enabled:
            self.wake_enabled = False
            self.conversation_active = False
            self.wake_button.configure(text="Hands-free: Off")
            self._pause_audio_listeners()
            if self.listening:
                self._capture_generation += 1
                self.listening = False
                try:
                    sd.stop()
                except Exception:
                    pass
                self.voice_button.configure(state=tk.NORMAL)
            self.voice_state = "stopped"
            self._set_status("Microphone stopped. Select Hands-free: Off to restart.")
            return

        self.wake_enabled = True
        self.conversation_active = False
        self.wake_button.configure(text="Hands-free: On")
        if self.busy or self.listening:
            self._set_status("Listening will start when the current task is finished.")
            return
        self._start_wake_listener()

    def _start_wake_listener(self):
        self._start_listener("wake")

    def _start_conversation_listener(self):
        self._start_listener("conversation")

    def _start_listener(self, mode):
        if (self._closed or not self.wake_enabled or self.busy or self.listening
                or self.wake_listener is not None or self.conversation_listener is not None
                or self._wake_start_in_progress):
            return

        self._wake_generation += 1
        generation = self._wake_generation
        self._wake_start_in_progress = True
        self.voice_state = f"starting_{mode}"
        if mode == "wake":
            self._set_status("Starting local wake listening...")
        else:
            self._set_status("Starting local conversation listening...")
        self._listener_start_thread = threading.Thread(
            target=self._start_listener_worker,
            args=(mode, generation), daemon=True
        )
        self._listener_start_thread.start()

    def _start_listener_worker(self, mode, generation):
        listener = None
        error = None
        try:
            voice_model = self._get_voice_model()
            if (self._closed or not self.wake_enabled
                    or generation != self._wake_generation):
                self._post_ui("listener_start_finished", generation, mode, None, None)
                return
            status_callback = lambda message: self._post_ui(
                "listener_status", generation, message
            )
            if mode == "wake":
                listener = WakeListener(
                    voice_model,
                    on_wake=lambda audio, complete, command_audio: self._post_ui(
                        "wake_detected", generation, audio, complete, command_audio
                    ),
                    status_callback=status_callback
                )
            else:
                callbacks = dict(
                    on_utterance=lambda text: self._post_ui(
                        "conversation_utterance", generation, text),
                    on_timeout=lambda: self._post_ui(
                        "conversation_timeout", generation),
                    silence_timeout=CONVERSATION_SILENCE_TIMEOUT,
                    status_callback=status_callback)
                if os.environ.get("TRON_ASR_ENGINE", "vosk").casefold() == "whisper":
                    listener = WhisperConversationListener(language=self.voice_language, **callbacks)
                else:
                    listener = ConversationListener(voice_model, **callbacks)
            listener.start()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
            if listener is not None:
                listener.stop()
                listener = None

        with self._wake_lock:
            if listener is not None:
                self._pending_wake_listener = listener
            stale = (self._closed or not self.wake_enabled
                     or generation != self._wake_generation)

        if stale and listener is not None:
            listener.stop()
            with self._wake_lock:
                if self._pending_wake_listener is listener:
                    self._pending_wake_listener = None
            listener = None
        self._post_ui(
            "listener_start_finished", generation, mode, listener, error
        )

    def _get_voice_model(self):
        with self._model_lock:
            if self.voice_model is None:
                if not os.path.isdir(MODEL_PATH):
                    raise FileNotFoundError(f"Vosk model folder not found: {MODEL_PATH}")
                self.voice_model = Model(MODEL_PATH)
            return self.voice_model

    def _handle_listener_start_finished(self, generation, mode, listener, error):
        self._wake_start_in_progress = False
        self._listener_start_thread = None
        with self._wake_lock:
            if self._pending_wake_listener is listener:
                self._pending_wake_listener = None
        if self._closed:
            if listener is not None:
                listener.stop()
            return
        if not self.wake_enabled or generation != self._wake_generation:
            if listener is not None:
                listener.stop()
            if self.wake_enabled:
                self._resume_listening()
            return
        if error:
            self._disable_wake_after_error()
            self._set_status(f"Microphone listening failed: {error}")
            self.add_message("TRON", f"Microphone listening failed: {error}")
            return
        if mode == "wake":
            self.wake_listener = listener
            self.voice_state = "wake"
            self._set_status(
                f"Microphone active — waiting for 'TRON' or 'Hey TRON' on "
                f"{listener.device_name}. Select Hands-free: On to turn it off."
            )
        else:
            self.conversation_listener = listener
            self.voice_state = "conversation"
            self._set_status(
                f"Microphone active — listening for your next sentence on "
                f"{listener.device_name}."
            )
        deferred = self._deferred_listener_events
        self._deferred_listener_events = []
        for event, args in deferred:
            if args[0] == self._wake_generation:
                if event == "wake_detected":
                    self._handle_wake_detected(*args)
                elif event == "conversation_utterance":
                    self._handle_conversation_utterance(*args)

    def _handle_wake_detected(self, generation, utterance_audio, complete_utterance,
                              command_audio=None):
        voice_diagnostic(
            "wake-ui-event-received",
            event_generation=generation,
            current_generation=self._wake_generation,
            voice_state=self.voice_state,
            complete_utterance=complete_utterance,
            utterance_samples=(len(utterance_audio) if utterance_audio is not None else 0),
            command_samples=(len(command_audio) if command_audio is not None else 0),
        )
        if self._closed or not self.wake_enabled or generation != self._wake_generation:
            voice_diagnostic("wake-ui-event-discarded", reason="closed-disabled-or-stale-generation")
            return
        if self.voice_state == "starting_wake":
            self._deferred_listener_events.append((
                "wake_detected", (
                    generation, utterance_audio, complete_utterance, command_audio
                )
            ))
            return
        if self.voice_state != "wake":
            voice_diagnostic(
                "wake-ui-event-discarded",
                reason="unexpected-voice-state",
                voice_state=self.voice_state,
            )
            return
        # Invalidate queued status events from the wake stream as it closes.
        self._wake_generation += 1
        transcript_generation = self._wake_generation
        listener = self.wake_listener
        self.wake_listener = None
        if listener is not None:
            listener.stop()
        self.voice_state = "transcribing_initial"
        if not complete_utterance or command_audio is None or not len(command_audio):
            voice_diagnostic(
                "wake-ui-route",
                handler="wake-only-fallback-and-conversation-listener",
                command_samples=(len(command_audio) if command_audio is not None else 0),
            )
            self.conversation_active = True
            self._set_status(
                "Wake phrase heard, but no complete command was safely captured. "
                "Please say your request again."
            )
            self.add_message(
                "TRON", "I heard my name, but couldn't safely separate a command "
                "from the wake phrase. Please say your request again."
            )
            self._start_conversation_listener()
            return
        self._set_status("Wake phrase heard — understanding your complete request.")
        voice_diagnostic(
            "wake-ui-route",
            handler="initial-command-transcriber",
            command_samples=len(command_audio),
        )
        threading.Thread(
            target=self._transcribe_initial_request,
            args=(command_audio, transcript_generation), daemon=True
        ).start()

    def _transcribe_initial_request(self, audio, generation):
        try:
            if os.environ.get("TRON_ASR_ENGINE", "vosk").casefold() == "whisper":
                from app.local_whisper import transcribe
                result = {"text": transcribe(audio, language=self.voice_language), "result": []}
            else:
                recognizer = KaldiRecognizer(self._get_voice_model(), VOSK_RATE)
                if hasattr(recognizer, "SetWords"):
                    recognizer.SetWords(True)
                result = transcribe_vosk(audio, recognizer)
            raw_text = result.get("text", "").strip()
            text = _strip_wake_prefix(raw_text)
            voice_diagnostic(
                "initial-command-transcript",
                input_rate_hz=VOSK_RATE,
                channels=1,
                samples_16khz=len(audio),
                duration_seconds=len(audio) / VOSK_RATE,
                raw_transcript=raw_text,
                submitted_transcript=text,
                wake_prefix_removed=(raw_text != text),
                word_timings=result.get("result"),
            )
            self._post_ui("initial_transcript", generation, text, None)
        except Exception as exc:
            self._post_ui(
                "initial_transcript", generation, "",
                f"{type(exc).__name__}: {exc}"
            )

    def _handle_initial_transcript(self, generation, text, error):
        voice_diagnostic(
            "initial-transcript-ui-handler",
            event_generation=generation,
            current_generation=self._wake_generation,
            transcript=text,
            error=error,
        )
        if (self._closed or not self.wake_enabled
                or generation != self._wake_generation):
            return
        if error:
            self._disable_wake_after_error()
            self._set_status(f"Initial voice capture failed: {error}")
            self.add_message("TRON", f"Voice input failed: {error}")
            return
        self.conversation_active = True
        if text:
            self.entry.delete(0, tk.END)
            self.entry.insert(0, text)
            self._send_voice_message()
            if not self.busy:
                self._resume_listening()
        else:
            self._set_status(
                "Microphone active — please repeat your request after the wake phrase."
            )
            self.add_message(
                "TRON", "I heard the wake phrase, but not a command. "
                "Please say your request again."
            )
            self._start_conversation_listener()

    def _handle_conversation_utterance(self, generation, text):
        voice_diagnostic(
            "follow-up-ui-handler",
            event_generation=generation,
            current_generation=self._wake_generation,
            voice_state=self.voice_state,
            transcript=text,
        )
        if (self._closed or not self.wake_enabled
                or generation != self._wake_generation):
            return
        if self.voice_state == "starting_conversation":
            self._deferred_listener_events.append((
                "conversation_utterance", (generation, text)
            ))
            return
        if not self.conversation_active:
            return
        listener = self.conversation_listener
        self.conversation_listener = None
        self._wake_generation += 1
        if listener is not None:
            listener.stop()
        self.entry.delete(0, tk.END)
        self.entry.insert(0, text)
        self._send_voice_message()
        if not self.busy:
            self._resume_listening()

    def _handle_conversation_timeout(self, generation):
        if (self._closed or not self.wake_enabled or not self.conversation_active
                or generation != self._wake_generation):
            return
        listener = self.conversation_listener
        self.conversation_listener = None
        self._wake_generation += 1
        if listener is not None:
            listener.stop()
        self.conversation_active = False
        self.voice_state = "idle"
        self._set_status("Conversation paused — waiting for 'TRON' or 'Hey TRON'.")
        self._start_wake_listener()

    def _handle_listener_status(self, generation, message):
        if (self._closed or not self.wake_enabled
                or generation != self._wake_generation):
            return
        lowered = message.casefold()
        if "error" in lowered or "stopped after an error" in lowered:
            self._disable_wake_after_error()
            self._set_status(f"Microphone listening failed: {message}")
            self.add_message("TRON", f"Microphone listening failed: {message}")
        elif message.startswith("Audio input active:"):
            if self.voice_state == "wake":
                self._set_status(
                    "Microphone active — audio frames received; waiting for "
                    "'TRON' or 'Hey TRON'."
                )
            elif self.voice_state == "conversation":
                self._set_status(
                    "Microphone active — audio frames received; waiting for your next sentence."
                )
        elif message.startswith("Wake phrase detected; listening briefly"):
            self._set_status(
                "Wake phrase detected — listening for the rest of your request."
            )
        elif message.startswith("Microphone status:"):
            self._set_status(message)

    def _disable_wake_after_error(self):
        self.wake_enabled = False
        self.conversation_active = False
        self._wake_generation += 1
        self._pause_audio_listeners()
        self.wake_button.configure(text="Hands-free: Off")
        if self.voice_state != "processing":
            self.voice_state = "stopped"

    def _pause_audio_listeners(self):
        self._wake_generation += 1
        self._deferred_listener_events.clear()
        listeners = [self.wake_listener, self.conversation_listener]
        self.wake_listener = None
        self.conversation_listener = None
        with self._wake_lock:
            pending = self._pending_wake_listener
            self._pending_wake_listener = None
        listeners.append(pending)
        for listener in listeners:
            if listener is not None:
                listener.stop()
        if self.voice_state in {"wake", "conversation", "starting_wake", "starting_conversation"}:
            self.voice_state = "idle"

    def toggle_voice_language(self):
        if self.listening or self.busy:
            return
        self.voice_language = "auto" if self.voice_language == "en" else "en"
        self.voice_language_button.configure(
            text="Voice: English" if self.voice_language == "en" else "Voice: Auto language")

    def toggle_reply_mode(self):
        self.spoken_replies = not self.spoken_replies
        self.reply_mode_button.configure(
            text="Replies: Text + voice" if self.spoken_replies else "Replies: Text only")
        if not self.spoken_replies:
            self._speech_cancel.set()

    def _reply_complete(self, reply):
        if self.spoken_replies and reply.strip():
            self._pause_audio_listeners()
            self.busy = True
            self.voice_state = "speaking"
            self.send_button.configure(state=tk.DISABLED)
            self.voice_button.configure(state=tk.DISABLED)
            self._speech_cancel.clear()
            self._set_status("TRON is speaking. Microphone off.")
            def speak():
                try:
                    from app.local_tts import speak_text
                    speak_text(reply, cancelled=self._speech_cancel.is_set)
                    self._post_ui("speech_finished", None)
                except Exception as exc:
                    self._post_ui("speech_finished", str(exc))
            threading.Thread(target=speak, daemon=True).start()
        else:
            self._finish_reply()

    def _finish_reply(self, error=None):
        # One wake phrase authorizes only one request, never an automatic follow-up.
        self.conversation_active = False
        self.busy = False
        self.send_button.configure(state=tk.NORMAL)
        self.voice_button.configure(state=tk.NORMAL)
        self.entry.focus_set()
        self.voice_state = "idle"
        self._resume_listening()
        if error:
            self._set_status("Speech output unavailable. Text reply is still shown.")

    def _resume_listening(self):
        if self.wake_enabled and not self._closed and not self.busy and not self.listening:
            if self.conversation_active:
                self._start_conversation_listener()
            else:
                self._start_wake_listener()
        else:
            if not self.wake_enabled:
                self._set_status("Microphone stopped — listening is off.")

    def _set_status(self, message):
        if not self._closed:
            self.status.configure(text=message)

    def _send_voice_message(self):
        """Route recognized text through normal chat with voice-only intent repair."""
        self._voice_submission = True
        try:
            return self.send_message()
        finally:
            self._voice_submission = False

    def _post_ui(self, event, *args):
        if not self._closed:
            self._ui_events.put((event, args))

    def _drain_ui_events(self):
        if self._closed:
            return
        while True:
            try:
                event, args = self._ui_events.get_nowait()
            except queue.Empty:
                break
            if event == "voice_finished":
                self.finish_voice_input(*args)
            elif event == "capture_status":
                generation, message = args
                if generation == self._capture_generation and self.listening:
                    self._set_status(message)
            elif event == "listener_start_finished":
                self._handle_listener_start_finished(*args)
            elif event == "wake_detected":
                self._handle_wake_detected(*args)
            elif event == "initial_transcript":
                self._handle_initial_transcript(*args)
            elif event == "conversation_utterance":
                self._handle_conversation_utterance(*args)
            elif event == "conversation_timeout":
                self._handle_conversation_timeout(*args)
            elif event == "listener_status":
                self._handle_listener_status(*args)
            elif event == "message_finished":
                self.finish_message(*args)
            elif event == "speech_finished":
                self._finish_reply(*args)
        if not self._closed:
            self.root.after(75, self._drain_ui_events)

    def close_window(self):
        if self._closed:
            return
        self._closed = True
        self._speech_cancel.set()
        self.wake_enabled = False
        self.conversation_active = False
        self._wake_generation += 1
        self._capture_generation += 1
        with self._wake_lock:
            listeners = (
                self.wake_listener, self.conversation_listener,
                self._pending_wake_listener
            )
            self.wake_listener = None
            self.conversation_listener = None
            self._pending_wake_listener = None
        for listener in listeners:
            if listener is not None:
                listener.stop()
        start_thread = self._listener_start_thread
        if start_thread and start_thread is not threading.current_thread():
            start_thread.join(timeout=3)
        self._listener_start_thread = None
        if self.listening:
            self.listening = False
            try:
                sd.stop()
            except Exception:
                pass
        self.root.destroy()

    def send_message(self, event=None):
        if self.busy or self._closed:
            return "break"

        message = self.entry.get().strip()
        if not message:
            return "break"

        self.entry.delete(0, tk.END)
        self.add_message("You", message)
        self._pause_audio_listeners()
        self.conversation_active = False

        command = message.casefold().strip()

        if command in {"hey tron", "hey, tron", "hi tron"}:
            self.add_message("TRON", "I'm here. What do you need?")
            self._reply_complete("I'm here. What do you need?")
            return "break"

        if command == "memories":
            self.show_memories()
            self._resume_listening()
            return "break"

        if command.startswith("edit memory "):
            self.edit_memory_command(message)
            self._resume_listening()
            return "break"

        if command.startswith("delete memory "):
            self.delete_memory_command(message)
            self._resume_listening()
            return "break"

        if command == "clear memories":
            self.confirm_clear_memories()
            self._resume_listening()
            return "break"

        if self._voice_submission:
            local_reply = local_time_reply(message, allow_asr_repair=True)
        else:
            local_reply = local_time_reply(message)
        if local_reply is not None:
            self.assistant.record_exchange(message, local_reply)
            self.add_message("TRON", local_reply)
            self._reply_complete(local_reply)
            return "break"

        self.busy = True
        self.send_button.configure(state=tk.DISABLED)
        self.voice_button.configure(state=tk.DISABLED)
        self.voice_state = "processing"
        if self.wake_enabled:
            self._set_status("Microphone stopped — TRON is processing your request.")
        else:
            self._set_status("TRON is thinking... (microphone stopped)")

        threading.Thread(
            target=self.process_message,
            args=(message,),
            daemon=True
        ).start()

        return "break"

    def process_message(self, message):
        try:
            reply = self.assistant.generate_reply(message)
        except Exception as exc:
            reply = (
                f"Sorry, something went wrong: "
                f"{type(exc).__name__}: {exc}"
            )

        memory_notice = None

        try:
            candidate = self.memory.suggest_memory(message)

            if candidate:
                existing = self.memory.list_memories()
                duplicate = any(
                    item["content"].casefold() == candidate.casefold()
                    for item in existing
                )

                if not duplicate:
                    result = self.memory.save_confirmed(candidate)

                    if result["success"]:
                        memory_notice = (
                            "I saved this to long-term memory: "
                            + candidate
                        )
                    else:
                        memory_notice = result["message"]

        except Exception as exc:
            memory_notice = (
                "I couldn't update long-term memory: "
                f"{type(exc).__name__}: {exc}"
            )

        self._post_ui("message_finished", reply, memory_notice)

    def finish_message(self, reply, memory_notice):
        self.add_message("TRON", reply)

        if memory_notice:
            self.add_message("TRON", memory_notice)

        self._reply_complete(reply)

    def show_memories(self):
        try:
            memories = self.memory.list_memories()
        except Exception as exc:
            self.add_message("TRON", f"Couldn't read memories: {exc}")
            return

        if not memories:
            self.add_message("TRON", "No saved memories.")
            return

        lines = [
            f"ID {item['id']}: {item['content']}"
            for item in memories
        ]
        self.add_message(
            "TRON", "Saved memories:\n" + "\n".join(lines)
        )

    def edit_memory_command(self, message):
        command_text = message[len("edit memory "):].strip()

        if "|" not in command_text:
            self.add_message(
                "TRON",
                "Use: edit memory ID | new memory text\n"
                "Example: edit memory 2 | My favorite color is green"
            )
            return

        memory_id_text, new_content = command_text.split("|", 1)
        memory_id_text = memory_id_text.strip()
        new_content = new_content.strip()

        if not memory_id_text.isdigit() or not new_content:
            self.add_message(
                "TRON",
                "Please provide a valid memory ID and non-empty text."
            )
            return

        memory_id = int(memory_id_text)

        try:
            updated = self.memory.edit_memory(memory_id, new_content)
        except Exception as exc:
            self.add_message("TRON", f"Couldn't edit memory: {exc}")
            return

        if updated:
            self.add_message(
                "TRON", f"Updated memory {memory_id}: {new_content}"
            )
        else:
            self.add_message(
                "TRON", f"No memory found with ID {memory_id}."
            )

    def delete_memory_command(self, message):
        parts = message.split()

        if len(parts) != 3 or not parts[2].isdigit():
            self.add_message(
                "TRON",
                "Use: delete memory ID (example: delete memory 2)"
            )
            return

        memory_id = int(parts[2])

        try:
            deleted = self.memory.delete_memory(memory_id)
        except Exception as exc:
            self.add_message("TRON", f"Couldn't delete memory: {exc}")
            return

        if deleted:
            self.add_message("TRON", f"Deleted memory {memory_id}.")
        else:
            self.add_message(
                "TRON", f"No memory found with ID {memory_id}."
            )

    def confirm_clear_memories(self):
        answer = messagebox.askyesno(
            "Clear all memories?",
            "This permanently deletes all saved TRON memories. Continue?",
            parent=self.root
        )

        if not answer:
            self.add_message(
                "TRON", "Cancelled. Your memories were kept."
            )
            return

        try:
            result = self.memory.clear_all_memories(confirmed=True)
            self.add_message("TRON", result["message"])
        except Exception as exc:
            self.add_message(
                "TRON", f"Couldn't clear memories: {exc}"
            )


def main(*, start_listening=False):
    # Keep the concrete provider choice at the application composition root;
    # TRONChat itself depends only on the provider contract.
    from app.core.ollama_provider import OllamaProvider

    mutex = _acquire_single_instance_mutex()
    if mutex is None:
        return
    kernel32, handle = mutex
    try:
        root = tk.Tk()
        if start_listening:
            TRONChat(root, assistant=OllamaProvider())
        else:
            TRONChat(root, assistant=OllamaProvider(), start_listening=False)
        root.mainloop()
    finally:
        if handle is not None:
            kernel32.CloseHandle(handle)


if __name__ == "__main__":
    main()
