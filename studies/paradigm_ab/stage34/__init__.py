"""Stage 3-4 fold-model loader and score-cache builder for Run-3 Scouting VVV + VH."""

from .model_loader import (
    ArmFoldPredictor,
    combine_blend_logits,
    ensure_feature_frame,
    load_arm_fold_predictor,
    required_input_columns,
    score_batch,
)

__all__ = [
    "ArmFoldPredictor",
    "combine_blend_logits",
    "ensure_feature_frame",
    "load_arm_fold_predictor",
    "required_input_columns",
    "score_batch",
]
