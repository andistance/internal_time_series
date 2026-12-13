"""Math text token-state Best-of-N; original math CLI preserved."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from ablation.ablation_1_tokens.transformer_bon_ablation_1_tokens.text import runtime
if __name__=="__main__": runtime.main()
