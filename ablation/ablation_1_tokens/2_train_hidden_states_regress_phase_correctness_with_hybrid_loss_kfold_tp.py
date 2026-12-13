"""hidden_states token-state regression trainer; original training arguments plus representation options."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0,str(ROOT))
from ablation.ablation_1_tokens.training import initialize
initialize(globals(),'regression','hidden_states')
if __name__=="__main__": main()
