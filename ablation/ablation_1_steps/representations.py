"""Reuse the frozen source models and exact token alignment, without another dataset forward."""
from ablation.ablation_1_tokens.representations import (
    align, embedding_weight, embedding_fingerprint, model_identity, pieces_for_text, step_token_ends,
)
