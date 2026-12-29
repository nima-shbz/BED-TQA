"""Budgeted detection for table question answering."""
__version__ = "0.2.0"

from .interleaved_online import InterleavedOnlinePolicy as OnlinePolicy
from .policies import BatchPolicy as NonInterleavedOnlinePolicy

__all__ = ["OnlinePolicy", "NonInterleavedOnlinePolicy"]
