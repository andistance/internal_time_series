"""Importable three-signal token-state runtime, including multiprocessing workers."""
from .runtime_hooks import initialize
initialize(globals(), multi=True)
