"""Math entry: original four-dimensional scorer, existing caches only."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts.transformer_bon import cache_only_runtime
if __name__ == "__main__":
    cache_only_runtime.main()
