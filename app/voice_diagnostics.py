"""Opt-in, console-only diagnostics for local speech recognition."""

import json
import os


def voice_diagnostic(stage, **details):
    """Print temporary diagnostic details only when explicitly enabled.

    This function never writes to a file or sends data to a service. Transcript
    text is included only when the user enables TRON_VOICE_DIAGNOSTICS=1.
    """
    if os.environ.get("TRON_VOICE_DIAGNOSTICS") != "1":
        return
    try:
        payload = json.dumps(details, ensure_ascii=False, default=str)
        print(f"[TRON voice diagnostic] {stage}: {payload}", flush=True)
    except Exception:
        # Diagnostics must never interrupt audio capture or chat.
        pass
