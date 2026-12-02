"""Reusable multi-signal Transformer Best-of-N evaluation.

The package is deliberately separate from :mod:`scripts.transformer_bon` so
the existing benchmark runners keep their original behavior.  Dataset-specific
entry points can inject :class:`MultiSignalBestOfNService` anywhere the legacy
service is accepted.
"""

from .config import MultiSignalBestOfNConfig
from .service import MultiSignalBestOfNService

__all__ = ["MultiSignalBestOfNConfig", "MultiSignalBestOfNService"]
