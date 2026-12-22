"""CMS-compliant plotting utilities, figure templates, and compliance checker."""

from __future__ import annotations

from .check_cms_figure import check
from .cms_figs import (
    heatmap,
    ofat_effects,
    roc_curves,
    shape_by_score_bin,
    stack_with_ratio,
    training_curves,
)
from .cms_style import (
    ALLOWED_PRIVATE_LABELS,
    BAND_GREY_DARK,
    BAND_GREY_LIGHT,
    BAND_GREY_MID,
    DATA_COLOR,
    DIVIDER_GREY,
    MIN_FONT_SIZE_PT,
    PETROFF6,
    PETROFF10,
    SEQ_CMAP,
    CMSFigureComplianceError,
    add_labels,
    format_lumi_label,
    palette_for,
    save,
    setup,
)

__all__ = [
    "ALLOWED_PRIVATE_LABELS",
    "BAND_GREY_DARK",
    "BAND_GREY_LIGHT",
    "BAND_GREY_MID",
    "CMSFigureComplianceError",
    "DATA_COLOR",
    "DIVIDER_GREY",
    "MIN_FONT_SIZE_PT",
    "PETROFF6",
    "PETROFF10",
    "SEQ_CMAP",
    "add_labels",
    "check",
    "format_lumi_label",
    "heatmap",
    "ofat_effects",
    "palette_for",
    "roc_curves",
    "save",
    "setup",
    "shape_by_score_bin",
    "stack_with_ratio",
    "training_curves",
]
