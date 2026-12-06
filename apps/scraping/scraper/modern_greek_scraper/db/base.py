"""Base classes for database components."""

from typing import Any

__all__ = ["Singleton"]


class Singleton:
    """Base class implementing singleton pattern."""

    _instances: dict[type, Any] = {}

    def __new__(cls, *args, **kwargs):
        """
        Ensure only one instance exists per class.
        """
        if cls not in Singleton._instances:
            Singleton._instances[cls] = super().__new__(cls)
        return Singleton._instances[cls]
