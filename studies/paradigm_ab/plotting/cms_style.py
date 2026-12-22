"""Shared CMS figure styling, labelling, palette constants, and safe saving."""

from __future__ import annotations

from importlib import metadata as importlib_metadata
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

from cycler import cycler
import matplotlib as mpl
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.font_manager import FontProperties, findSystemFonts, findfont, fontManager
from matplotlib.text import Text
from matplotlib.transforms import ScaledTranslation
import mplhep
import mplhep_data
import numpy as np
import scipy

# Official CMS categorical and sequential palettes (CAT plotting guidelines).
PETROFF6: tuple[str, ...] = (
    "#5790fc",
    "#f89c20",
    "#e42536",
    "#964a8b",
    "#9c9ca1",
    "#7a21dd",
)
PETROFF10: tuple[str, ...] = (
    "#3f90da",
    "#ffa90e",
    "#bd1f01",
    "#94a4a2",
    "#832db6",
    "#a96b59",
    "#e76300",
    "#b9ac70",
    "#717581",
    "#92dadd",
)
DATA_COLOR: str = "black"
SEQ_CMAP: str = "viridis"

# Achromatic grey shades for uncertainty hatching, blinded bands, and reference guides.
BAND_GREY_LIGHT: str = "#d9d9d9"
BAND_GREY_MID: str = "#808080"
BAND_GREY_DARK: str = "#4d4d4d"
DIVIDER_GREY: str = "#cccccc"

# Allowed non-public CMS labels from CMS FigGuidelines TWiki & CAT general guidelines.
ALLOWED_PRIVATE_LABELS: dict[str, str] = {
    "sim": "Private work (CMS simulation)",
    "data_sim": "Private work (CMS data/simulation)",
    "data": "Private work (CMS data)",
}

# Minimum font size (pt) on a ~10-inch CMS figure canvas so that text remains
# >= half of standard 10 pt paper body text when scaled to 90 mm single-column width:
# 5.0 pt / (90 mm / 25.4 mm/in) = 14.11 pt -> 14.0 pt floor.
MIN_FONT_SIZE_PT: float = 14.0

_FONTS_REGISTERED: bool = False


class CMSFigureComplianceError(ValueError):
    """Raised when a figure fails one or more CMS style compliance checks."""

    def __init__(self, violations: list[str]) -> None:
        self.violations = list(violations)
        summary = "\n".join(f"  - {item}" for item in self.violations)
        super().__init__(
            f"Figure failed {len(self.violations)} CMS compliance check(s):\n{summary}"
        )


def _register_tex_gyre_heros() -> None:
    """Register bundled TeX Gyre Heros fonts from mplhep_data and verify resolution."""
    global _FONTS_REGISTERED
    if not _FONTS_REGISTERED:
        font_root = Path(mplhep_data.__file__).resolve().parent / "fonts"
        if font_root.is_dir():
            for font_file in findSystemFonts(fontpaths=[str(font_root)]):
                fontManager.addfont(font_file)
        _FONTS_REGISTERED = True

    for style_name in ("normal", "italic"):
        resolved = findfont(
            FontProperties(family="TeX Gyre Heros", style=style_name, weight="normal"),
            fallback_to_default=False,
        )
        if "texgyreheros" not in Path(resolved).name.lower():
            raise RuntimeError(
                f"Expected TeX Gyre Heros ({style_name}) font file, got {resolved!r}"
            )


def palette_for(n_categories: int) -> tuple[str, ...]:
    """Return the CMS Petroff categorical palette slice for n_categories <= 10."""
    if n_categories < 1:
        raise ValueError(f"n_categories must be >= 1, got {n_categories}")
    if n_categories <= 6:
        return PETROFF6[:n_categories]
    if n_categories <= 10:
        return PETROFF10[:n_categories]
    raise ValueError(
        f"CMS categorical Petroff palettes support at most 10 categories, got {n_categories}"
    )


def setup(n_colors: int = 6) -> None:
    """Apply CMS mplhep style with TeX Gyre Heros, 4-sided inward ticks, no grid, and Petroff cycle."""
    if n_colors < 1 or n_colors > 10:
        raise ValueError(f"n_colors must be between 1 and 10, got {n_colors}")

    _register_tex_gyre_heros()
    mplhep.style.use("CMS")

    palette = PETROFF6 if n_colors <= 6 else PETROFF10
    overrides: dict[str, Any] = {
        "text.usetex": False,
        "font.family": "sans-serif",
        "font.sans-serif": ["TeX Gyre Heros", "Helvetica", "Arial"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "TeX Gyre Heros",
        "mathtext.it": "TeX Gyre Heros:italic",
        "mathtext.bf": "TeX Gyre Heros:bold",
        "mathtext.sf": "TeX Gyre Heros",
        "mathtext.tt": "TeX Gyre Heros",
        "mathtext.cal": "TeX Gyre Heros",
        "mathtext.default": "regular",
        "font.size": 20.0,
        "axes.labelsize": 21.0,
        "axes.titlesize": 20.0,
        "xtick.labelsize": 16.5,
        "ytick.labelsize": 16.5,
        "legend.fontsize": 16.0,
        "legend.title_fontsize": 16.0,
        "legend.frameon": False,
        "axes.grid": False,
        "axes.linewidth": 1.8,
        "axes.prop_cycle": cycler("color", list(palette)),
        "axes.unicode_minus": False,
        "xtick.direction": "in",
        "xtick.major.size": 10.0,
        "xtick.minor.size": 5.0,
        "xtick.major.pad": 11.0,
        "xtick.top": True,
        "xtick.bottom": True,
        "xtick.major.top": True,
        "xtick.major.bottom": True,
        "xtick.minor.top": True,
        "xtick.minor.bottom": True,
        "xtick.minor.visible": True,
        "ytick.direction": "in",
        "ytick.major.size": 10.0,
        "ytick.minor.size": 5.0,
        "ytick.major.pad": 11.0,
        "ytick.left": True,
        "ytick.right": True,
        "ytick.major.left": True,
        "ytick.major.right": True,
        "ytick.minor.left": True,
        "ytick.minor.right": True,
        "ytick.minor.visible": True,
        "image.cmap": SEQ_CMAP,
        "savefig.dpi": 300,
        "savefig.transparent": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
    for key, value in overrides.items():
        if key in mpl.rcParams:
            mpl.rcParams[key] = value


def format_lumi_label(
    lumi_fb: float | int | str | None = None,
    energy: str = "13.6 TeV",
) -> str:
    """Format the compact CMS out-of-frame luminosity and centre-of-mass energy label."""
    energy_str = energy.strip()
    if not energy_str:
        raise ValueError("energy string must be non-empty")
    if "sqrt" in energy_str.lower():
        raise ValueError(f"energy must not contain 'sqrt': {energy!r}")

    if lumi_fb is None:
        return f"({energy_str})"

    if isinstance(lumi_fb, (int, float)):
        if lumi_fb <= 0:
            raise ValueError(f"lumi_fb must be positive when provided, got {lumi_fb}")
        lumi_str = f"{lumi_fb:g}"
    else:
        lumi_str = str(lumi_fb).strip()
        if not lumi_str:
            raise ValueError("lumi_fb string must be non-empty when provided")
        if any(token in lumi_str for token in ("L=", "L_int", "sqrt", "fb")):
            raise ValueError(
                f"Pass numeric value for lumi_fb without 'L' or units, got {lumi_fb!r}"
            )
    return f"{lumi_str} fb$^{{-1}}$ ({energy_str})"


def add_labels(
    ax: Axes,
    content: str,
    lumi_fb: float | int | str | None = None,
    energy: str = "13.6 TeV",
    *,
    label_fontsize: float = 19.0,
    lumi_fontsize: float = 18.5,
    pad_pt: float = 16.0,
    lumi_pad_pt: float = 6.0,
) -> tuple[Text, Text]:
    """Add CMS Private work in-frame italic label and out-of-frame luminosity/energy text."""
    if content not in ALLOWED_PRIVATE_LABELS:
        raise ValueError(
            f"content must be one of {tuple(ALLOWED_PRIVATE_LABELS)}, got {content!r}"
        )
    if label_fontsize < MIN_FONT_SIZE_PT or lumi_fontsize < MIN_FONT_SIZE_PT:
        raise ValueError(
            f"Label font sizes must be >= {MIN_FONT_SIZE_PT} pt, got "
            f"label={label_fontsize}, lumi={lumi_fontsize}"
        )
    _register_tex_gyre_heros()

    fig = ax.figure
    private_transform = ax.transAxes + ScaledTranslation(
        pad_pt / 72.0, -pad_pt / 72.0, fig.dpi_scale_trans
    )
    private_text = ax.text(
        0.0,
        1.0,
        ALLOWED_PRIVATE_LABELS[content],
        transform=private_transform,
        ha="left",
        va="top",
        fontproperties=FontProperties(
            family="TeX Gyre Heros",
            style="italic",
            weight="normal",
            size=label_fontsize,
        ),
        color="black",
        zorder=20,
    )

    lumi_transform = ax.transAxes + ScaledTranslation(
        0.0, lumi_pad_pt / 72.0, fig.dpi_scale_trans
    )
    lumi_text = ax.text(
        1.0,
        1.0,
        format_lumi_label(lumi_fb=lumi_fb, energy=energy),
        transform=lumi_transform,
        ha="right",
        va="bottom",
        fontproperties=FontProperties(
            family="TeX Gyre Heros",
            style="normal",
            weight="normal",
            size=lumi_fontsize,
        ),
        color="black",
        zorder=20,
    )
    return private_text, lumi_text


def _package_version(dist_name: str, fallback: str = "unknown") -> str:
    """Return installed distribution version string without raising."""
    try:
        return importlib_metadata.version(dist_name)
    except importlib_metadata.PackageNotFoundError:
        return fallback


def save(
    fig: Figure,
    path_stem: str | os.PathLike[str],
    provenance: dict[str, Any],
    *,
    dpi: int = 300,
) -> dict[str, Path]:
    """Run CMS compliance checks and write <stem>.pdf, <stem>.png, and <stem>.json."""
    if not isinstance(provenance, dict):
        raise TypeError(f"provenance must be a dict, got {type(provenance).__name__}")
    if dpi < 200:
        raise ValueError(f"dpi must be >= 200 for CMS figures, got {dpi}")

    stem_str = os.fspath(path_stem)
    if not stem_str or stem_str.endswith(("/", "\\")):
        raise ValueError(f"Invalid path_stem: {path_stem!r}")

    pdf_path = Path(f"{stem_str}.pdf")
    png_path = Path(f"{stem_str}.png")
    json_path = Path(f"{stem_str}.json")

    existing = [str(p) for p in (pdf_path, png_path, json_path) if p.exists()]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing output file(s): {', '.join(existing)}"
        )

    from .check_cms_figure import check

    violations = check(fig)
    if violations:
        raise CMSFigureComplianceError(violations)

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(pdf_path, dpi=dpi)
    fig.savefig(png_path, dpi=dpi)

    timestamp = subprocess.check_output(["date", "-Iseconds"], text=True).strip()
    caller_script = provenance.get("script_path")
    if caller_script is None:
        caller_script = os.path.abspath(sys.argv[0]) if sys.argv and sys.argv[0] else ""

    payload: dict[str, Any] = {
        "provenance": dict(provenance),
        "timestamp": timestamp,
        "script_path": str(caller_script),
        "python_executable": sys.executable,
        "python_version": sys.version.split()[0],
        "packages": {
            "matplotlib": mpl.__version__,
            "mplhep": _package_version("mplhep", getattr(mplhep, "__version__", "unknown")),
            "mplhep_data": _package_version("mplhep_data"),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
        },
        "dpi": dpi,
        "outputs": {
            "pdf": str(pdf_path),
            "png": str(png_path),
            "json": str(json_path),
        },
        "compliance_check": {
            "passed": True,
            "violations": [],
        },
    }

    with open(json_path, "x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, default=str)
        handle.write("\n")

    return {"pdf": pdf_path, "png": png_path, "json": json_path}
