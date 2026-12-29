"""Small deterministic commands answered from local system information."""

import re
from datetime import datetime


_NON_WORD = re.compile(r"[^a-z0-9]+")
_WAKE_PREFIX = re.compile(r"^(?:hey )?tron(?: |$)")
_TIME_QUERIES = {
    "what is the time",
    "whats the time",
    "what time is it",
    "what is time",
    "whats time",
    "tell me the time",
    "tell me time",
    "current time",
    "time now",
    "what is the time now",
    "whats the time now",
    "what time is it now",
    "what time",
    "what time now",
    "what time is today",
    "what time is it today",
    "whats the time today",
    "what is the time today",
    "what time today",
    "tell me the time today",
}
# These two observed substitutions are accepted only in the voice-only,
# exactly-two-word "<opener> time" context below. They are not text rewrites.
_DATE_QUERIES = {
    "what is the date", "whats the date", "what is the date today",
    "whats the date today", "what date is it", "what date is it today",
    "what day is it", "what day is it today", "todays date",
    "tell me the date", "tell me todays date", "current date",
    "what is todays date", "whats todays date",
}
_ASR_DATE_QUERIES = {"boss the date", "whats that day today", "what is that day today"}
_ASR_TIME_QUERY_OPENERS = {"oscar", "monster"}


def local_time_reply(message, now=None, allow_asr_repair=False):
    """Return a local-clock answer for a recognized time query, else None.

    ``allow_asr_repair`` is reserved for text produced by local speech
    recognition. Its narrow two-word rule handles an observed recognizer
    confusion without globally rewriting user text or accepting any phrase
    that merely contains the word "time".
    """
    text = str(message).casefold().replace("’", "'").replace("'s", "s")
    normalized = _NON_WORD.sub(" ", text).strip()
    normalized = " ".join(normalized.split())
    normalized = _WAKE_PREFIX.sub("", normalized, count=1)
    normalized = normalized[4:] if normalized.startswith("and ") else normalized
    if normalized in _DATE_QUERIES or (allow_asr_repair and normalized in _ASR_DATE_QUERIES):
        local_now = now if now is not None else datetime.now().astimezone()
        return f"Today is {local_now.strftime('%A, %B')} {local_now.day}, {local_now.year}."
    is_time_query = normalized in _TIME_QUERIES
    if (allow_asr_repair and not is_time_query
            and normalized.split()[-1:] == ["time"]
            and len(normalized.split()) == 2
            and normalized.split()[0] in _ASR_TIME_QUERY_OPENERS):
        is_time_query = True
    if not is_time_query:
        return None
    local_now = now if now is not None else datetime.now().astimezone()
    return f"It's {local_now.strftime('%I:%M %p').lstrip('0')} local time."
