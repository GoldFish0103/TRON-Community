
import re


class MemoryDetector:
    """Detect likely useful long-term memories using local rules."""

    EXPLICIT_PREFIXES = (
        "remember that ",
        "remember this: ",
        "remember ",
        "save this: ",
        "save to memory: ",
        "don't forget that ",
        "do not forget that ",
        "yaad rakhna ",
        "yeh yaad rakhna ",
        "is baat ko yaad rakhna ",
        "save kar lo ",
    )

    PREFERENCE_PREFIXES = (
        "i prefer ",
        "i like ",
        "i dislike ",
        "i hate ",
        "my favorite ",
        "my favourite ",
        "my name is ",
        "call me ",
        "always ",
        "never ",
        "from now on, ",
        "going forward, ",
        "i usually ",
        "i often ",
        "i don't like ",
        "i do not like ",
        "mujhe pasand hai ",
        "mujhe pasand nahi ",
        "mujhe nahi pasand ",
        "mera naam ",
        "meri pasand ",
        "hamesha ",
        "ainda ",
        "aaj ke baad ",
        "mujhe ",
    )

    PROJECT_PREFIXES = (
        "i'm building ",
        "i am building ",
        "i'm working on ",
        "i am working on ",
        "my project is ",
        "my current project is ",
        "i work as ",
        "my job is ",
        "i study ",
        "i am studying ",
        "mera project ",
        "main bana raha hoon ",
        "main bana rahi hoon ",
        "main kaam kar raha hoon ",
        "main kaam kar rahi hoon ",
        "main parh raha hoon ",
        "main parh rahi hoon ",
    )

    SENSITIVE_PATTERNS = (
        r"\bpassword\b",
        r"\bpasscode\b",
        r"\bverification code\b",
        r"\bone[- ]time password\b",
        r"\botp\b",
        r"\bapi[- ]?key\b",
        r"\bsecret key\b",
        r"\bprivate key\b",
        r"\baccess token\b",
        r"\bauthentication token\b",
        r"\bcredit card\b",
        r"\bdebit card\b",
        r"\bcvv\b",
        r"\bsocial security\b",
        r"\bpassword hai\b",
        r"\bmera password\b",
        r"\bmera otp\b",
        r"\bapi key hai\b",
    )

    TEMPORARY_PREFIXES = (
        "what time is it",
        "what's the weather",
        "what is the weather",
        "remind me today to ",
        "i am eating ",
        "i'm eating ",
        "i am going to eat ",
        "i'm going to eat ",
        "aaj main kha raha hoon ",
        "aaj main kha rahi hoon ",
    )

    def detect(self, message):
        """Return a memory candidate, or None. Does not save it."""
        if not isinstance(message, str):
            return None

        text = " ".join(message.strip().split())

        if not text or len(text) > 500:
            return None

        lowered = text.casefold()

        # Do not save anything that appears to contain sensitive data.
        if any(
            re.search(pattern, lowered)
            for pattern in self.SENSITIVE_PATTERNS
        ):
            return None

        # Ignore common temporary statements and questions.
        if any(
            lowered.startswith(prefix)
            for prefix in self.TEMPORARY_PREFIXES
        ):
            return None

        # Explicit memory requests have priority.
        for prefix in self.EXPLICIT_PREFIXES:
            if lowered.startswith(prefix):
                candidate = text[len(prefix):].strip()
                return candidate or None

        # Stable preferences, identity, and recurring instructions.
        for prefix in self.PREFERENCE_PREFIXES:
            if lowered.startswith(prefix):
                return text

        # Ongoing projects, work, and studies.
        for prefix in self.PROJECT_PREFIXES:
            if lowered.startswith(prefix):
                return text

        return None
