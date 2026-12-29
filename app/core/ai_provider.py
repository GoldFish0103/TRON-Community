
from abc import ABC, abstractmethod


class AIProvider(ABC):
    """Base interface for any AI model connected to TRON."""

    name = "base"

    @abstractmethod
    def generate_reply(self, message: str) -> str:
        """Generate a reply to the user's message."""
        raise NotImplementedError

    def record_exchange(self, message: str, reply: str) -> None:
        """Record an exchange handled locally without calling the provider.

        Providers with conversational history can override this hook. Stateless
        providers may leave the default implementation unchanged.
        """
        del message, reply

    def is_available(self) -> bool:
        """Check whether this provider is ready to use."""
        return True
