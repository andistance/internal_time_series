"""File-path bridge whose worker functions retain importable package identities."""
from ablation.ablation_2.transformer_bon_ablation_2 import runtime_multi as _runtime
globals().update({k: v for k, v in vars(_runtime).items() if not k.startswith("__")})
