"""Importable multiprocessing shim for the multi-signal legacy runtime.

The research script has a numeric filename and is normally loaded with
``importlib``.  vLLM can spawn subprocesses that need to import functions
defined by that script while unpickling.  Executing it in this stable package
module gives those functions an importable ``__module__`` without changing the
research implementation itself.
"""

from pathlib import Path

_SCRIPT_PATH = (
    Path(__file__).resolve().parents[1]
    / "3_best_of_n_via_phases_scores_qwen_vllm_multi_signal.py"
)

# Keep the legacy script's __file__ semantics: it resolves build_data/ and
# other repository-relative resources from the scripts directory.
globals()["__file__"] = str(_SCRIPT_PATH)
exec(compile(_SCRIPT_PATH.read_text(encoding="utf-8"), str(_SCRIPT_PATH), "exec"), globals(), globals())
