"""Math Best-of-N: original prob signal, token states, unchanged original CLI."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ablation.ablation_2.transformer_bon_ablation_2 import runtime_prob
if __name__ == "__main__":
    runtime_prob.main()
