"""Automatic CMS figure style compliance checker."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Iterable

from matplotlib import colormaps
from matplotlib import colors as mcolors
from matplotlib import font_manager as fm
from matplotlib import lines as mlines
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.legend import Legend
from matplotlib.text import Text
from matplotlib.transforms import Bbox
import numpy as np

from .cms_style import (
    ALLOWED_PRIVATE_LABELS,
    MIN_FONT_SIZE_PT,
    PETROFF6,
    PETROFF10,
)

_ALLOWED_PRIVATE_TEXTS = frozenset(ALLOWED_PRIVATE_LABELS.values())
_PUBLIC_CMS_PREFIXES = (
    "CMS",
    "CMS Simulation",
    "CMS Preliminary",
    "CMS Supplementary",
    "CMS Work in progress",
    "CMS Simulation Preliminary",
    "CMS Simulation Supplementary",
    "CMS Simulation Work in progress",
)
_SINGLE_ENERGY_RE = r"\(\d+(?:\.\d+)?(?:\s+and\s+\d+(?:\.\d+)?)?\s*TeV\)"
_SINGLE_LUMI_RE = r"\d+(?:\.\d+)?\s*fb\$\^\{-1\}\$\s*" + _SINGLE_ENERGY_RE
_LUMI_LABEL_RE = re.compile(
    rf"^(?:{_SINGLE_ENERGY_RE}|{_SINGLE_LUMI_RE}(?:\s*\+\s*{_SINGLE_LUMI_RE})*)$"
)

_PETROFF_RGB = np.array([mcolors.to_rgb(c) for c in (PETROFF6 + PETROFF10)], dtype=float)
_VIRIDIS_RGB = np.asarray(colormaps["viridis"](np.linspace(0.0, 1.0, 256))[:, :3], dtype=float)
_COLOR_TOL = 0.015
_NORMAL_WEIGHTS = {"normal", "regular", 400, "400"}


def _is_colorbar_axes(ax: Axes) -> bool:
    """Return True if ax is a matplotlib colorbar axes."""
    return getattr(ax, "_colorbar", None) is not None or ax.get_label() == "<colorbar>"


def _is_tex_gyre_heros(txt: Text) -> tuple[bool, str]:
    """Verify that a Text artist resolves to bundled TeX Gyre Heros."""
    try:
        resolved = fm.findfont(txt.get_fontproperties(), fallback_to_default=False)
    except Exception as exc:  # pragma: no cover - defensive
        return False, str(exc)
    name = Path(resolved).name.lower()
    return ("texgyreheros" in name), resolved


def _is_achromatic(rgb: np.ndarray, tol: float = _COLOR_TOL) -> bool:
    """Return True for black, white, and neutral grey shades."""
    return float(np.max(rgb) - np.min(rgb)) <= tol


def _is_allowed_rgba(rgba: object, *, allow_viridis: bool = False) -> bool:
    """Check whether a single RGBA colour belongs to CMS Petroff, black/white/grey, or viridis."""
    arr = np.asarray(mcolors.to_rgba(rgba), dtype=float)
    if arr[3] <= 1e-6:
        return True
    rgb = arr[:3]
    if _is_achromatic(rgb):
        return True
    dists = np.linalg.norm(_PETROFF_RGB - rgb[None, :], axis=1)
    if float(np.min(dists)) <= _COLOR_TOL:
        return True
    if allow_viridis:
        v_dists = np.linalg.norm(_VIRIDIS_RGB - rgb[None, :], axis=1)
        if float(np.min(v_dists)) <= _COLOR_TOL:
            return True
    return False


def _inspect_rgba_array(
    colors_obj: object,
    source_desc: str,
    violations: list[str],
    *,
    allow_viridis: bool = False,
) -> None:
    """Inspect a scalar or array of RGBA colours and record any non-compliant entry."""
    if colors_obj is None:
        return
    if isinstance(colors_obj, str):
        if colors_obj.strip().lower() in ("", "none"):
            return
        arr = mcolors.to_rgba_array(colors_obj)
    else:
        raw = np.asarray(colors_obj)
        if raw.size == 0:
            return
        arr = mcolors.to_rgba_array(colors_obj)
    for row in arr:
        if not _is_allowed_rgba(row, allow_viridis=allow_viridis):
            hex_col = mcolors.to_hex(row[:3])
            violations.append(
                f"Disallowed colour {hex_col} on {source_desc}; must use PETROFF6/PETROFF10, "
                "black/white/grey, or viridis."
            )
            return


def _check_private_label(
    fig: Figure,
    main_ax: Axes,
    renderer: object,
    violations: list[str],
) -> set[Text]:
    """Verify exactly one in-frame italic TeX Gyre Heros private-work label in upper-left."""
    candidates: list[Text] = []
    for txt in list(fig.texts) + [t for ax in fig.axes for t in ax.texts]:
        if txt.get_visible() and txt.get_text().strip():
            candidates.append(txt)

    matched: list[Text] = []
    for txt in candidates:
        content = txt.get_text().strip()
        if content in _ALLOWED_PRIVATE_TEXTS:
            matched.append(txt)
        elif (
            content in _PUBLIC_CMS_PREFIXES
            or content.startswith("CMS ")
            or (
                any(tok in content for tok in ("Preliminary", "Supplementary", "Work in progress"))
                and "Private work" not in content
            )
        ):
            violations.append(
                f"Forbidden public CMS label {content!r}; non-public work must use Private work (...)."
            )

    if len(matched) != 1:
        violations.append(
            f"Expected exactly 1 Private work label from {sorted(_ALLOWED_PRIVATE_TEXTS)}, "
            f"found {len(matched)}."
        )
        return set(matched)

    txt = matched[0]
    if txt.get_fontstyle() != "italic":
        violations.append(
            f"Private work label must be italic, got fontstyle={txt.get_fontstyle()!r}."
        )
    if txt.get_fontweight() not in _NORMAL_WEIGHTS:
        violations.append(
            f"Private work label must be non-bold, got fontweight={txt.get_fontweight()!r}."
        )
    ok_font, resolved = _is_tex_gyre_heros(txt)
    if not ok_font or "italic" not in Path(resolved).name.lower():
        violations.append(
            f"Private work label must resolve to italic TeX Gyre Heros, resolved to {resolved!r}."
        )

    tb = txt.get_window_extent(renderer)
    ab = main_ax.get_window_extent(renderer)
    if tb.x0 < ab.x0 - 1.0 or tb.x1 > ab.x1 + 1.0 or tb.y0 < ab.y0 - 1.0 or tb.y1 > ab.y1 + 1.0:
        violations.append(
            "Private work label must sit inside the main axes frame (in-frame upper left)."
        )
    else:
        x_left_frac = (tb.x0 - ab.x0) / max(ab.width, 1.0)
        y_top_frac = (tb.y1 - ab.y0) / max(ab.height, 1.0)
        if not (0.005 <= x_left_frac <= 0.25 and 0.75 <= y_top_frac <= 0.995):
            violations.append(
                f"Private work label must be in the upper-left interior of the main axes "
                f"(x_left_frac={x_left_frac:.3f}, y_top_frac={y_top_frac:.3f})."
            )
    return set(matched)


def _check_lumi_label(
    fig: Figure,
    main_ax: Axes,
    renderer: object,
    private_texts: set[Text],
    violations: list[str],
) -> set[Text]:
    """Verify compact out-of-frame upper-right luminosity/energy label aligned to main_ax."""
    candidates: list[Text] = []
    for txt in list(fig.texts) + [t for ax in fig.axes for t in ax.texts]:
        if txt in private_texts:
            continue
        if txt.get_visible() and txt.get_text().strip():
            candidates.append(txt)

    matched = [t for t in candidates if _LUMI_LABEL_RE.match(t.get_text().strip())]
    if len(matched) != 1:
        bad_lumi = [
            t.get_text().strip()
            for t in candidates
            if any(k in t.get_text() for k in ("fb", "TeV", "sqrt", "Lumi", "L="))
        ]
        detail = f" (saw candidate text(s): {bad_lumi})" if bad_lumi else ""
        violations.append(
            f"Expected exactly 1 compact luminosity/energy label matching CMS format "
            f"'<lumi> fb$^{{-1}}$ (<E> TeV)' or '(<E> TeV)', found {len(matched)}{detail}."
        )
        return set(matched)

    txt = matched[0]
    if txt.get_fontstyle() != "normal":
        violations.append(
            f"Luminosity/energy label must not be italic, got {txt.get_fontstyle()!r}."
        )
    if txt.get_fontweight() not in _NORMAL_WEIGHTS:
        violations.append(
            f"Luminosity/energy label must be non-bold, got {txt.get_fontweight()!r}."
        )
    ok_font, resolved = _is_tex_gyre_heros(txt)
    if not ok_font:
        violations.append(
            f"Luminosity/energy label must use TeX Gyre Heros, resolved to {resolved!r}."
        )

    tb = txt.get_window_extent(renderer)
    ab = main_ax.get_window_extent(renderer)
    fig_h_px = max(fig.bbox.height, 1.0)
    if tb.y0 < ab.y1 - 1.0 or tb.y0 > ab.y1 + 0.15 * fig_h_px:
        violations.append(
            "Luminosity/energy label must be placed out-of-frame directly above the main axes."
        )
    tol_right = max(10.0, 0.05 * ab.width)
    if abs(tb.x1 - ab.x1) > tol_right or tb.x0 < ab.x0 + 0.25 * ab.width:
        violations.append(
            "Luminosity/energy label must be right-aligned to the upper-right edge of the main axes."
        )
    return set(matched)


def _in_bounds_ticks(axis: object, lims: tuple[float, float]) -> list[object]:
    """Return major ticks whose coordinate lies within the visible axis limits."""
    lo, hi = min(lims[0], lims[1]), max(lims[0], lims[1])
    span = max(hi - lo, 1e-12)
    eps = 1e-6 * span
    return [t for t in axis.get_major_ticks() if (lo - eps) <= float(t.get_loc()) <= (hi + eps)]


def _check_ticks_and_grid(fig: Figure, data_axes: list[Axes], violations: list[str]) -> None:
    """Verify inward major ticks on all 4 sides of every data axes and no visible grid lines."""
    for idx, ax in enumerate(fig.axes):
        ticks = (
            ax.xaxis.get_major_ticks()
            + ax.xaxis.get_minor_ticks()
            + ax.yaxis.get_major_ticks()
            + ax.yaxis.get_minor_ticks()
        )
        grid_on = any(t.gridline.get_visible() for t in ticks) or any(
            line.get_visible() for line in ax.get_xgridlines() + ax.get_ygridlines()
        )
        if grid_on:
            violations.append(f"Grid lines must not be visible (found visible grid on axes[{idx}]).")

    for idx, ax in enumerate(data_axes):
        xticks = _in_bounds_ticks(ax.xaxis, ax.get_xlim())
        yticks = _in_bounds_ticks(ax.yaxis, ax.get_ylim())

        sides = {
            "bottom": [t.tick1line for t in xticks if t.tick1line.get_visible() and t.tick1line.get_markersize() > 0],
            "top": [t.tick2line for t in xticks if t.tick2line.get_visible() and t.tick2line.get_markersize() > 0],
            "left": [t.tick1line for t in yticks if t.tick1line.get_visible() and t.tick1line.get_markersize() > 0],
            "right": [t.tick2line for t in yticks if t.tick2line.get_visible() and t.tick2line.get_markersize() > 0],
        }
        expected_inward_marker = {
            "bottom": mlines.TICKUP,
            "top": mlines.TICKDOWN,
            "left": mlines.TICKRIGHT,
            "right": mlines.TICKLEFT,
        }
        for side_name, lines_list in sides.items():
            if not lines_list:
                violations.append(f"Missing tick marks on {side_name} side of data axes[{idx}].")
            else:
                expected_m = expected_inward_marker[side_name]
                if any(line.get_marker() != expected_m for line in lines_list):
                    violations.append(
                        f"Tick marks on {side_name} side of data axes[{idx}] must point inward."
                    )


def _check_colors(fig: Figure, violations: list[str]) -> None:
    """Verify every line, patch, collection, and image uses Petroff, black/white/grey, or viridis."""
    for idx, ax in enumerate(fig.axes):
        for img in ax.images:
            if not img.get_visible():
                continue
            cmap_name = img.get_cmap().name
            if cmap_name != "viridis":
                violations.append(
                    f"2D image on axes[{idx}] uses colormap {cmap_name!r}; must use 'viridis'."
                )

        for col in ax.collections:
            if not col.get_visible():
                continue
            if col.get_array() is not None and col.cmap is not None:
                cmap_name = col.get_cmap().name
                if cmap_name != "viridis":
                    violations.append(
                        f"Scalar-mapped collection on axes[{idx}] uses colormap {cmap_name!r}; "
                        "must use 'viridis'."
                    )
            else:
                _inspect_rgba_array(
                    col.get_facecolor(), f"collection facecolor on axes[{idx}]", violations
                )
                _inspect_rgba_array(
                    col.get_edgecolor(), f"collection edgecolor on axes[{idx}]", violations
                )

        for line in ax.lines:
            if not line.get_visible():
                continue
            xdata = np.asarray(line.get_xdata())
            ydata = np.asarray(line.get_ydata())
            if xdata.size == 0 and ydata.size == 0:
                continue
            if line.get_linestyle() not in ("None", "none", ""):
                _inspect_rgba_array(
                    line.get_color(), f"line colour on axes[{idx}] ({line.get_label()!r})", violations
                )
            if line.get_marker() not in ("None", "none", "", None):
                _inspect_rgba_array(
                    line.get_markerfacecolor(),
                    f"marker facecolor on axes[{idx}] ({line.get_label()!r})",
                    violations,
                )
                _inspect_rgba_array(
                    line.get_markeredgecolor(),
                    f"marker edgecolor on axes[{idx}] ({line.get_label()!r})",
                    violations,
                )

        for patch in ax.patches:
            if not patch.get_visible():
                continue
            _inspect_rgba_array(
                patch.get_facecolor(), f"patch facecolor on axes[{idx}]", violations
            )
            if patch.get_linewidth() > 0:
                _inspect_rgba_array(
                    patch.get_edgecolor(), f"patch edgecolor on axes[{idx}]", violations
                )


def _collect_text_artists(
    fig: Figure,
    renderer: object,
) -> tuple[list[tuple[str, Text]], list[tuple[str, Bbox]]]:
    """Collect visible non-empty text artists for font checks and bounding boxes for layout checks."""
    font_items: list[tuple[str, Text]] = []
    layout_boxes: list[tuple[str, Bbox]] = []

    for i, txt in enumerate(fig.texts):
        if txt.get_visible() and txt.get_text().strip():
            desc = f"fig.text[{i}] ({txt.get_text().strip()!r})"
            font_items.append((desc, txt))
            layout_boxes.append((desc, txt.get_window_extent(renderer)))

    for ax_idx, ax in enumerate(fig.axes):
        for i, txt in enumerate(ax.texts):
            if txt.get_visible() and txt.get_text().strip():
                desc = f"axes[{ax_idx}].text[{i}] ({txt.get_text().strip()!r})"
                font_items.append((desc, txt))
                layout_boxes.append((desc, txt.get_window_extent(renderer)))

        for slot_name, txt in (
            ("xlabel", ax.xaxis.label),
            ("ylabel", ax.yaxis.label),
            ("title", ax.title),
            ("x_offset", ax.xaxis.get_offset_text()),
            ("y_offset", ax.yaxis.get_offset_text()),
        ):
            if txt.get_visible() and txt.get_text().strip():
                desc = f"axes[{ax_idx}].{slot_name} ({txt.get_text().strip()!r})"
                font_items.append((desc, txt))
                layout_boxes.append((desc, txt.get_window_extent(renderer)))

        for axis_name, axis, lims in (
            ("x", ax.xaxis, ax.get_xlim()),
            ("y", ax.yaxis, ax.get_ylim()),
        ):
            for tick in _in_bounds_ticks(axis, lims):
                for side_idx, lbl in ((1, tick.label1), (2, tick.label2)):
                    if lbl.get_visible() and lbl.get_text().strip():
                        desc = f"axes[{ax_idx}].{axis_name}tick{side_idx} ({lbl.get_text().strip()!r})"
                        font_items.append((desc, lbl))
                        layout_boxes.append((desc, lbl.get_window_extent(renderer)))

        leg: Legend | None = ax.get_legend()
        if leg is not None and leg.get_visible():
            for j, ltxt in enumerate(leg.get_texts()):
                if ltxt.get_visible() and ltxt.get_text().strip():
                    font_items.append(
                        (f"axes[{ax_idx}].legend.text[{j}] ({ltxt.get_text().strip()!r})", ltxt)
                    )
            ltitle = leg.get_title()
            if ltitle is not None and ltitle.get_visible() and ltitle.get_text().strip():
                font_items.append(
                    (f"axes[{ax_idx}].legend.title ({ltitle.get_text().strip()!r})", ltitle)
                )
            layout_boxes.append((f"axes[{ax_idx}].legend", leg.get_window_extent(renderer)))

    return font_items, layout_boxes


def _check_fonts_overlaps_bounds(
    fig: Figure,
    renderer: object,
    violations: list[str],
) -> None:
    """Verify minimum font size, TeX Gyre Heros font, zero overlaps, and canvas bounds."""
    font_items, layout_boxes = _collect_text_artists(fig, renderer)

    for desc, txt in font_items:
        fsize = float(txt.get_fontsize())
        if fsize < MIN_FONT_SIZE_PT - 1e-6:
            violations.append(
                f"Font size {fsize:.1f} pt on {desc} is below minimum {MIN_FONT_SIZE_PT:.1f} pt."
            )
        ok_font, resolved = _is_tex_gyre_heros(txt)
        if not ok_font:
            violations.append(
                f"Text artist {desc} does not resolve to TeX Gyre Heros (got {resolved!r})."
            )

    n_boxes = len(layout_boxes)
    for i in range(n_boxes):
        name_a, box_a = layout_boxes[i]
        for j in range(i + 1, n_boxes):
            name_b, box_b = layout_boxes[j]
            ix = min(box_a.x1, box_b.x1) - max(box_a.x0, box_b.x0)
            iy = min(box_a.y1, box_b.y1) - max(box_a.y0, box_b.y0)
            if ix > 1.0 and iy > 1.0:
                violations.append(
                    f"Overlapping boxes: {name_a} and {name_b} overlap by {ix:.1f}x{iy:.1f} px."
                )

    canvas_box = fig.bbox
    tol = 2.0
    for desc, box in layout_boxes:
        if (
            box.x0 < canvas_box.x0 - tol
            or box.y0 < canvas_box.y0 - tol
            or box.x1 > canvas_box.x1 + tol
            or box.y1 > canvas_box.y1 + tol
        ):
            violations.append(
                f"Element {desc} extends outside figure canvas "
                f"(box=({box.x0:.1f},{box.y0:.1f},{box.x1:.1f},{box.y1:.1f}), "
                f"canvas=({canvas_box.x0:.1f},{canvas_box.y0:.1f},{canvas_box.x1:.1f},{canvas_box.y1:.1f}))."
            )

    for ax_idx, ax in enumerate(fig.axes):
        abox = ax.get_window_extent(renderer)
        if (
            abox.x0 < canvas_box.x0 - tol
            or abox.y0 < canvas_box.y0 - tol
            or abox.x1 > canvas_box.x1 + tol
            or abox.y1 > canvas_box.y1 + tol
        ):
            violations.append(f"Axes[{ax_idx}] frame extends outside figure canvas.")


def _check_axis_labels(
    data_axes: list[Axes],
    cbar_axes: list[Axes],
    violations: list[str],
) -> None:
    """Verify non-empty axis labels on all data axes and colorbars."""
    has_any_xlabel = False
    for idx, ax in enumerate(data_axes):
        if not ax.get_ylabel().strip():
            violations.append(f"Data axes[{idx}] has an empty y-axis label.")
        xlabel = ax.get_xlabel().strip()
        if xlabel:
            has_any_xlabel = True
        bottom_labels_visible = any(
            t.label1.get_visible() and t.label1.get_text().strip()
            for t in _in_bounds_ticks(ax.xaxis, ax.get_xlim())
        )
        if bottom_labels_visible and not xlabel:
            violations.append(
                f"Data axes[{idx}] displays x-tick labels but has an empty x-axis label."
            )

    if not has_any_xlabel:
        violations.append("Figure must have at least one non-empty x-axis label.")

    for idx, cax in enumerate(cbar_axes):
        if not cax.get_ylabel().strip() and not cax.get_xlabel().strip():
            violations.append(f"Colorbar axes[{idx}] has an empty label.")


def check(fig: Figure) -> list[str]:
    """Inspect a live matplotlib Figure against CMS figure guidelines; return list of violations."""
    if fig.canvas is None:
        FigureCanvasAgg(fig)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    data_axes: list[Axes] = [ax for ax in fig.axes if not _is_colorbar_axes(ax)]
    cbar_axes: list[Axes] = [ax for ax in fig.axes if _is_colorbar_axes(ax)]
    if not data_axes:
        return ["Figure contains no data axes."]

    main_ax = data_axes[0]
    violations: list[str] = []

    private_texts = _check_private_label(fig, main_ax, renderer, violations)
    _check_lumi_label(fig, main_ax, renderer, private_texts, violations)
    _check_ticks_and_grid(fig, data_axes, violations)
    _check_colors(fig, violations)
    _check_fonts_overlaps_bounds(fig, renderer, violations)
    _check_axis_labels(data_axes, cbar_axes, violations)

    return violations
