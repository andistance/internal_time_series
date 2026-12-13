"""Token-state counterpart of the original scalar trainer; identical training CLI."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ablation.ablation_2.training import initialize
initialize(globals(), 'scalar')
if __name__ == "__main__":
    main()
