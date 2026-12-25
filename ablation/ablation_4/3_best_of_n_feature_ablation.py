"""Math Best-of-N for three-input phase scorers; original evaluation CLI."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ablation.ablation_4 import runtime

if __name__ == "__main__":
    runtime.main()
