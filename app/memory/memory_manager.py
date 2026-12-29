
import re

from app.memory.long_term_memory import LongTermMemory
from app.memory.memory_detector import MemoryDetector


class MemoryManager:
    """Coordinate memory detection, local storage, and safe updates."""

    def __init__(self, db_path=None):
        self.storage = LongTermMemory(db_path=db_path)
        self.detector = MemoryDetector()

    def suggest_memory(self, message):
        return self.detector.detect(message)

    @staticmethod
    def _memory_key(content):
        """Return a key for preference types we can safely recognize."""
        text = " ".join(content.strip().casefold().split())

        patterns = (
            (r"^(?:my favorite|my favourite) color is .+$", "favorite_color"),
            (r"^my name is .+$", "name"),
            (r"^call me .+$", "name"),
            (r"^i prefer .+$", "preference"),
            (r"^i like .+$", "likes"),
            (r"^i dislike .+$", "dislikes"),
            (r"^i hate .+$", "dislikes"),
            (r"^mujhe .+ pasand hai$", "likes"),
            (r"^mujhe .+ pasand nahi hai$", "dislikes"),
        )

        for pattern, key in patterns:
            if re.fullmatch(pattern, text):
                return key

        return None

    def save_confirmed(self, candidate):
        """
        Save a memory, updating an existing memory of the same
        recognized type rather than accumulating contradictions.
        """
        if not isinstance(candidate, str) or not candidate.strip():
            return {
                "success": False,
                "message": "No valid memory was provided.",
                "memory_id": None,
            }

        candidate = " ".join(candidate.strip().split())

        try:
            existing_memories = self.storage.list_memories()
            candidate_key = self._memory_key(candidate)

            if candidate_key:
                for item in reversed(existing_memories):
                    existing_content = item.get("content", "")
                    existing_key = self._memory_key(existing_content)

                    if (
                        existing_key == candidate_key
                        and existing_content.casefold() != candidate.casefold()
                    ):
                        updated = self.storage.edit(
                            item["id"], candidate
                        )

                        if updated:
                            return {
                                "success": True,
                                "message": (
                                    "Updated existing memory: "
                                    + candidate
                                ),
                                "memory_id": item["id"],
                                "updated": True,
                            }

            # Avoid exact duplicates.
            for item in existing_memories:
                if item["content"].casefold() == candidate.casefold():
                    return {
                        "success": True,
                        "message": "This memory is already saved.",
                        "memory_id": item["id"],
                        "updated": False,
                    }

            memory_id = self.storage.add(candidate)
            return {
                "success": True,
                "message": f"Memory saved successfully: {candidate}",
                "memory_id": memory_id,
                "updated": False,
            }

        except (OSError, ValueError, RuntimeError) as exc:
            return {
                "success": False,
                "message": f"Memory was not saved: {exc}",
                "memory_id": None,
            }

    def list_memories(self):
        return self.storage.list_memories()

    def edit_memory(self, memory_id, new_content):
        try:
            return self.storage.edit(memory_id, new_content)
        except (OSError, ValueError):
            return False

    def delete_memory(self, memory_id):
        try:
            return self.storage.delete(memory_id)
        except OSError:
            return False

    def clear_all_memories(self, confirmed=False):
        if confirmed is not True:
            return {
                "success": False,
                "message": "Confirmation is required to clear all memories.",
                "deleted_count": 0,
            }

        try:
            count = self.storage.clear()
            return {
                "success": True,
                "message": f"Cleared {count} stored memories.",
                "deleted_count": count,
            }
        except OSError as exc:
            return {
                "success": False,
                "message": f"Could not clear memories: {exc}",
                "deleted_count": 0,
            }
