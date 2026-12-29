import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from datetime import datetime
from app.core.ollama_provider import OllamaProvider


def main():
    assistant = OllamaProvider()

    print("=" * 40)
    print("      TRON PERSONAL ASSISTANT")
    print("=" * 40)
    print(f"AI provider: {assistant.name} ({assistant.model})")
    print("Type 'help' for commands or 'exit' to quit.")

    while True:
        try:
            message = input("\nYou: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nTRON: Shutting down safely.")
            break

        if not message:
            continue

        command = message.lower()

        if command in {"exit", "quit"}:
            print("TRON: Goodbye.")
            break

        elif command == "help":
            print("Commands: help, time, about, exit")
            print("Other messages are sent to the local AI model.")

        elif command == "time":
            current_time = datetime.now().astimezone()
            print("TRON:", current_time.strftime("%Y-%m-%d %H:%M:%S %Z"))

        elif command == "about":
            print("TRON is your personal AI assistant project.")
            print("AI inference currently runs locally through Ollama.")

        else:
            print("TRON: Thinking...")
            reply = assistant.generate_reply(message)
            print(f"TRON: {reply}")


if __name__ == "__main__":
    main()