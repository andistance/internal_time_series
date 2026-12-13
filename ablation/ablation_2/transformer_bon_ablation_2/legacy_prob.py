"""File-path bridge for the original reusable service's runtime loader."""
from ablation.ablation_2.transformer_bon_ablation_2 import runtime_prob as _runtime
globals().update({k: v for k, v in vars(_runtime).items() if not k.startswith("__")})
