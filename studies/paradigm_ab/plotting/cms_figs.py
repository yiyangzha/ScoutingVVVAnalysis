"""CMS-compliant pure-array figure templates (zero file I/O)."""

from __future__ import annotations

from typing import Any, Sequence

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator, MaxNLocator, NullLocator
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
from scipy.stats import chi2

from . import cms_style


def _garwood_poisson_errors(counts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return asymmetric 68.27% CL Garwood Poisson lower and upper errors."""
    k = np.asarray(counts, dtype=float)
    if np.any(k < 0):
        raise ValueError("Data counts must be non-negative.")
    alpha = 1.0 - 0.6826894921370859
    lo = np.zeros_like(k)
    pos = k > 0
    lo[pos] = 0.5 * chi2.ppf(alpha / 2.0, 2.0 * k[pos])
    hi = 0.5 * chi2.ppf(1.0 - alpha / 2.0, 2.0 * (k + 1.0))
    return k - lo, hi - k


def _normalize_signal_arg(
    signal: (
        tuple[str, Sequence[float] | np.ndarray]
        | Sequence[tuple[str, Sequence[float] | np.ndarray]]
        | None
    ),
    nbins: int,
) -> list[tuple[str, np.ndarray]]:
    """Normalize optional single or multi-signal argument into a list of (label, array)."""
    if signal is None:
        return []
    if (
        isinstance(signal, tuple)
        and len(signal) == 2
        and isinstance(signal[0], str)
    ):
        items = [signal]
    else:
        items = list(signal)
    normalized: list[tuple[str, np.ndarray]] = []
    for label, arr in items:
        vals = np.asarray(arr, dtype=float)
        if vals.shape != (nbins,):
            raise ValueError(
                f"Signal {label!r} shape {vals.shape} does not match nbins=({nbins},)."
            )
        normalized.append((str(label), vals))
    return normalized


def _style_ratio_axes(ax_main: Axes, ax_ratio: Axes) -> None:
    """Apply clean CMS tick visibility and alignment between main and ratio panels."""
    ax_main.tick_params(axis="x", labelbottom=False)
    ax_ratio.yaxis.set_major_locator(MaxNLocator(nbins=5, prune="both"))
    ax_ratio.yaxis.set_minor_locator(AutoMinorLocator(2))


def stack_with_ratio(
    bin_edges: Sequence[float] | np.ndarray,
    backgrounds: Sequence[tuple[str, Sequence[float] | np.ndarray]],
    data: Sequence[float] | np.ndarray,
    *,
    signal: (
        tuple[str, Sequence[float] | np.ndarray]
        | Sequence[tuple[str, Sequence[float] | np.ndarray]]
        | None
    ) = None,
    mc_stat_err: Sequence[float] | np.ndarray | None = None,
    blind_range: tuple[float, float] | None = None,
    xlabel: str = r"$m_{\mathrm{SD}}$ [GeV]",
    ylabel: str = "Events / bin",
    ratio_ylabel: str = "Data / MC",
    content: str = "data_sim",
    lumi_fb: float | int | str | None = None,
    energy: str = "13.6 TeV",
    logy: bool = False,
    ratio_ylim: tuple[float, float] = (0.5, 1.5),
    extra_text: str | None = None,
    figsize: tuple[float, float] = (9.5, 9.5),
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Build a CMS stack plot with Garwood data errors, MC stat hatching, blinding, and Data/MC ratio."""
    edges = np.asarray(bin_edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("bin_edges must be a 1D strictly increasing array with >= 2 edges.")
    nbins = edges.size - 1
    widths = np.diff(edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    is_variable_bins = not np.allclose(widths, widths[0], rtol=1e-6, atol=0.0)

    if not backgrounds:
        raise ValueError("backgrounds must contain at least one (label, counts) entry.")
    bg_list: list[tuple[str, np.ndarray]] = []
    for label, arr in backgrounds:
        vals = np.asarray(arr, dtype=float)
        if vals.shape != (nbins,):
            raise ValueError(
                f"Background {label!r} shape {vals.shape} does not match nbins=({nbins},)."
            )
        if np.any(vals < 0):
            raise ValueError(f"Background {label!r} contains negative bin values.")
        bg_list.append((str(label), vals))

    sig_list = _normalize_signal_arg(signal, nbins)
    data_arr = np.asarray(data, dtype=float)
    if data_arr.shape != (nbins,):
        raise ValueError(f"data shape {data_arr.shape} does not match nbins=({nbins},).")

    n_cat = len(bg_list) + len(sig_list)
    cms_style.setup(n_colors=n_cat)
    palette = list(cms_style.palette_for(n_cat))
    if sig_list:
        sig_pref = (
            "#e42536",
            "#bd1f01",
            "#7a21dd",
            "#832db6",
            "#5790fc",
            "#3f90da",
            "#f89c20",
            "#ffa90e",
        )
        sig_colors: list[str] = []
        for pref in sig_pref:
            if len(sig_colors) == len(sig_list):
                break
            if pref in palette:
                sig_colors.append(pref)
                palette.remove(pref)
        while len(sig_colors) < len(sig_list):
            sig_colors.append(palette.pop(0))
        bg_colors = tuple(palette)
    else:
        sig_colors = []
        bg_colors = tuple(palette)

    mc_total = np.sum([vals for _, vals in bg_list], axis=0)
    if mc_stat_err is None:
        mc_err = np.sqrt(np.maximum(mc_total, 0.0))
    else:
        mc_err = np.asarray(mc_stat_err, dtype=float)
        if mc_err.shape != (nbins,):
            raise ValueError(
                f"mc_stat_err shape {mc_err.shape} does not match nbins=({nbins},)."
            )

    if blind_range is not None:
        b_lo, b_hi = float(blind_range[0]), float(blind_range[1])
        if b_lo >= b_hi:
            raise ValueError(f"blind_range must satisfy lo < hi, got {blind_range}.")
        blind_mask = (edges[1:] > b_lo) & (edges[:-1] < b_hi)
    else:
        b_lo, b_hi = 0.0, 0.0
        blind_mask = np.zeros(nbins, dtype=bool)
    unblind_mask = ~blind_mask

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.09)
    fig.subplots_adjust(left=0.145, right=0.96, top=0.92, bottom=0.10)
    ax_main = fig.add_subplot(gs[0])
    ax_ratio = fig.add_subplot(gs[1], sharex=ax_main)

    if blind_range is not None:
        ax_main.axvspan(
            b_lo,
            b_hi,
            facecolor=cms_style.BAND_GREY_LIGHT,
            alpha=0.55,
            edgecolor="none",
            zorder=1,
        )
        ax_ratio.axvspan(
            b_lo,
            b_hi,
            facecolor=cms_style.BAND_GREY_LIGHT,
            alpha=0.55,
            edgecolor="none",
            zorder=1,
        )

    cum = np.zeros(nbins, dtype=float)
    bg_handles: list[tuple[Any, str]] = []
    for (bg_label, bg_vals), color in zip(bg_list, bg_colors):
        next_cum = cum + bg_vals
        patch = ax_main.stairs(
            next_cum,
            edges,
            baseline=cum,
            fill=True,
            facecolor=color,
            edgecolor="black",
            linewidth=0.6,
            label=bg_label,
            zorder=2,
        )
        bg_handles.append((patch, bg_label))
        cum = next_cum

    stat_band_upper = mc_total + mc_err
    stat_band_lower = np.maximum(mc_total - mc_err, 0.0)
    mc_stat_patch = ax_main.stairs(
        stat_band_upper,
        edges,
        baseline=stat_band_lower,
        fill=True,
        facecolor="none",
        edgecolor=cms_style.BAND_GREY_DARK,
        hatch="////",
        linewidth=0.0,
        zorder=4,
    )

    sig_handles: list[tuple[Any, str]] = []
    sig_peak = 0.0
    for (sig_label, sig_vals), color in zip(sig_list, sig_colors):
        sig_peak = max(sig_peak, float(np.max(sig_vals)))
        line = ax_main.stairs(
            sig_vals,
            edges,
            fill=False,
            color=color,
            linewidth=2.5,
            zorder=5,
        )
        sig_handles.append((line, sig_label))

    # Plot strictly unblinded data only (never pass blinded bins to matplotlib).
    u_centers = centers[unblind_mask]
    u_data = data_arr[unblind_mask]
    u_err_lo, u_err_hi = _garwood_poisson_errors(u_data)
    u_xerr = 0.5 * widths[unblind_mask] if is_variable_bins else None
    data_container = ax_main.errorbar(
        u_centers,
        u_data,
        yerr=np.vstack([u_err_lo, u_err_hi]),
        xerr=u_xerr,
        fmt="o",
        color=cms_style.DATA_COLOR,
        ecolor=cms_style.DATA_COLOR,
        markersize=6.0,
        elinewidth=1.6,
        capsize=0.0,
        zorder=6,
    )

    # Ratio panel
    ax_ratio.axhline(
        1.0,
        color=cms_style.BAND_GREY_MID,
        linestyle="--",
        linewidth=1.3,
        zorder=1,
    )
    rel_err = np.where(mc_total > 0.0, mc_err / np.where(mc_total > 0.0, mc_total, 1.0), 0.0)
    ax_ratio.stairs(
        1.0 + rel_err,
        edges,
        baseline=1.0 - rel_err,
        fill=True,
        facecolor="none",
        edgecolor=cms_style.BAND_GREY_DARK,
        hatch="////",
        linewidth=0.0,
        zorder=2,
    )
    ratio_valid = unblind_mask & (mc_total > 0.0)
    if np.any(ratio_valid):
        r_vals = data_arr[ratio_valid] / mc_total[ratio_valid]
        r_lo, r_hi = _garwood_poisson_errors(data_arr[ratio_valid])
        r_yerr = np.vstack([r_lo / mc_total[ratio_valid], r_hi / mc_total[ratio_valid]])
        r_xerr = 0.5 * widths[ratio_valid] if is_variable_bins else None
        ax_ratio.errorbar(
            centers[ratio_valid],
            r_vals,
            yerr=r_yerr,
            xerr=r_xerr,
            fmt="o",
            color=cms_style.DATA_COLOR,
            ecolor=cms_style.DATA_COLOR,
            markersize=6.0,
            elinewidth=1.6,
            capsize=0.0,
            zorder=4,
        )

    ax_main.set_xlim(float(edges[0]), float(edges[-1]))
    ax_ratio.set_xlim(float(edges[0]), float(edges[-1]))
    ax_ratio.set_ylim(*ratio_ylim)
    ax_main.set_ylabel(ylabel)
    ax_ratio.set_xlabel(xlabel)
    ax_ratio.set_ylabel(ratio_ylabel)
    _style_ratio_axes(ax_main, ax_ratio)

    data_peak = float(np.max(u_data + u_err_hi)) if u_data.size else 0.0
    y_peak = max(float(np.max(stat_band_upper)), data_peak, sig_peak, 1.0)
    n_leg_items = 2 + len(sig_handles) + len(bg_handles) + (1 if blind_range is not None else 0)
    ncol = 2 if n_leg_items > 5 else 1
    if logy:
        ax_main.set_yscale("log")
        positive_vals = mc_total[mc_total > 0]
        min_pos = float(np.min(positive_vals)) if positive_vals.size else 0.1
        y_min = max(min(min_pos * 0.4, 0.5), 1e-3)
        y_max = y_peak * (10.0 ** (2.5 if ncol == 2 else 2.2))
        ax_main.set_ylim(y_min, y_max)
    else:
        ax_main.set_ylim(0.0, y_peak * (1.68 if ncol == 2 else 1.55))

    cms_style.add_labels(ax_main, content=content, lumi_fb=lumi_fb, energy=energy)

    if extra_text:
        ax_main.text(
            0.032,
            0.845,
            extra_text,
            transform=ax_main.transAxes,
            ha="left",
            va="top",
            fontsize=17.0,
            color="black",
            zorder=15,
        )

    ordered_handles: list[Any] = [data_container]
    ordered_labels: list[str] = ["Data"]
    for h, lbl in sig_handles:
        ordered_handles.append(h)
        ordered_labels.append(lbl)
    for h, lbl in reversed(bg_handles):
        ordered_handles.append(h)
        ordered_labels.append(lbl)
    ordered_handles.append(
        Patch(
            facecolor="none",
            edgecolor=cms_style.BAND_GREY_DARK,
            hatch="////",
            linewidth=0.6,
        )
    )
    ordered_labels.append("MC stat. unc.")
    if blind_range is not None:
        ordered_handles.append(
            Patch(
                facecolor=cms_style.BAND_GREY_LIGHT,
                edgecolor=cms_style.BAND_GREY_MID,
                linewidth=0.8,
                alpha=0.65,
            )
        )
        ordered_labels.append("Blinded")

    leg_anchor_y = 0.885 if ncol == 2 else 0.975
    ax_main.legend(
        ordered_handles,
        ordered_labels,
        loc="upper right",
        bbox_to_anchor=(0.98, leg_anchor_y),
        ncol=ncol,
        fontsize=15.0,
        columnspacing=1.0,
        handletextpad=0.5,
        borderpad=0.35,
    )

    return fig, (ax_main, ax_ratio)


def roc_curves(
    curves: Sequence[dict[str, Any]],
    *,
    xlabel: str = r"Signal efficiency $\varepsilon_{\mathrm{sig}}$",
    ylabel: str = r"Background efficiency $\varepsilon_{\mathrm{bkg}}$",
    content: str = "sim",
    lumi_fb: float | int | str | None = None,
    energy: str = "13.6 TeV",
    xlim: tuple[float, float] = (0.0, 1.0),
    ylim: tuple[float, float] | None = None,
    extra_text: str | None = None,
    figsize: tuple[float, float] = (9.5, 8.2),
) -> tuple[Figure, Axes]:
    """Build a CMS ROC curve plot with log-scale background efficiency and optional uncertainty bands."""
    if not curves:
        raise ValueError("curves must contain at least one curve dictionary.")
    n_curves = len(curves)
    cms_style.setup(n_colors=n_curves)
    palette = cms_style.palette_for(n_curves)
    linestyles = ("-", "--", "-.", ":", (0, (5, 2)), (0, (3, 1, 1, 1)))

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.145, right=0.96, top=0.915, bottom=0.125)

    min_pos_y = 1.0
    for idx, entry in enumerate(curves):
        label = str(entry["label"])
        sig_eff = np.asarray(entry["sig_eff"], dtype=float)
        bkg_eff = np.asarray(entry["bkg_eff"], dtype=float)
        if sig_eff.shape != bkg_eff.shape or sig_eff.ndim != 1:
            raise ValueError(f"ROC curve {label!r} requires matching 1D arrays.")

        color = entry.get("color", palette[idx])
        ls = entry.get("linestyle", linestyles[idx % len(linestyles)])

        valid = bkg_eff > 0.0
        if np.any(valid):
            min_pos_y = min(min_pos_y, float(np.min(bkg_eff[valid])))

        if "bkg_eff_lo" in entry and "bkg_eff_hi" in entry:
            lo = np.asarray(entry["bkg_eff_lo"], dtype=float)
            hi = np.asarray(entry["bkg_eff_hi"], dtype=float)
        elif "bkg_eff_err" in entry:
            err = np.asarray(entry["bkg_eff_err"], dtype=float)
            lo = np.maximum(bkg_eff - err, min_pos_y * 0.5)
            hi = np.minimum(bkg_eff + err, 1.0)
        else:
            lo = hi = None

        if lo is not None and hi is not None:
            band_valid = valid & (lo > 0.0) & (hi > 0.0)
            ax.fill_between(
                sig_eff[band_valid],
                lo[band_valid],
                hi[band_valid],
                color=color,
                alpha=0.22,
                edgecolor="none",
                zorder=2,
            )

        ax.plot(
            sig_eff[valid],
            bkg_eff[valid],
            color=color,
            linestyle=ls,
            linewidth=2.4,
            label=label,
            zorder=3,
        )

    ax.set_yscale("log")
    ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        y_floor = max(10.0 ** np.floor(np.log10(max(min_pos_y, 1e-6))), 1e-6)
        ax.set_ylim(y_floor, 2.5)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    cms_style.add_labels(ax, content=content, lumi_fb=lumi_fb, energy=energy)

    if extra_text:
        ax.text(
            0.032,
            0.84,
            extra_text,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=17.0,
            color="black",
            zorder=15,
        )

    ax.legend(
        loc="lower right",
        bbox_to_anchor=(0.975, 0.03),
        fontsize=15.5,
        borderpad=0.35,
    )
    return fig, ax


def ofat_effects(
    groups: Sequence[tuple[str, Sequence[tuple[Any, ...]]]],
    *,
    xlabel: str = r"$\Delta Z$ relative to reference",
    ylabel: str = "Configuration variant",
    reference_value: float = 0.0,
    reference_label: str = "Reference",
    content: str = "sim",
    lumi_fb: float | int | str | None = None,
    energy: str = "13.6 TeV",
    xlim: tuple[float, float] | None = None,
    figsize: tuple[float, float] | None = None,
) -> tuple[Figure, Axes]:
    """Build a horizontal one-factor-at-a-time variant comparison plot grouped by factor."""
    if not groups:
        raise ValueError("groups must contain at least one (group_name, variants) entry.")
    n_groups = len(groups)
    cms_style.setup(n_colors=n_groups)
    palette = cms_style.palette_for(n_groups)

    rows: list[tuple[float, str, float, float, float, str]] = []
    dividers: list[float] = []
    y_cursor = 0.0
    total_variants = 0
    for g_idx, (group_name, variants) in enumerate(groups):
        if not variants:
            raise ValueError(f"Group {group_name!r} must contain at least one variant.")
        color = palette[g_idx]
        for item in variants:
            if len(item) == 3:
                v_label, val, err = item
                err_lo = err_hi = float(err)
            elif len(item) == 4:
                v_label, val, err_lo_raw, err_hi_raw = item
                err_lo, err_hi = float(err_lo_raw), float(err_hi_raw)
            else:
                raise ValueError(
                    f"Variant {item!r} must have 3 or 4 elements (label, val, err[, err_hi])."
                )
            rows.append((y_cursor, str(v_label), float(val), err_lo, err_hi, color))
            y_cursor += 1.0
            total_variants += 1
        if g_idx < n_groups - 1:
            dividers.append(y_cursor - 0.1)
            y_cursor += 0.8

    if figsize is None:
        fig_h = max(7.2, 2.3 + 0.48 * (total_variants + 0.8 * max(n_groups - 1, 0)))
        figsize = (10.5, fig_h)

    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.33, right=0.96, top=0.92, bottom=0.115)

    y_bottom = rows[-1][0] + 0.85
    y_top_headroom = -2.4

    ref_line, = ax.plot(
        [reference_value, reference_value],
        [y_bottom, -0.65],
        color=cms_style.BAND_GREY_DARK,
        linestyle="--",
        linewidth=1.5,
        zorder=1,
        label=reference_label,
    )
    for div_y in dividers:
        ax.axhline(
            div_y,
            color=cms_style.DIVIDER_GREY,
            linestyle="-",
            linewidth=1.0,
            zorder=1,
        )

    y_ticks: list[float] = []
    y_labels: list[str] = []
    x_min_data = reference_value
    x_max_data = reference_value
    group_handles: list[Any] = [ref_line]
    group_labels: list[str] = [reference_label]
    seen_groups: set[str] = set()

    row_to_group: dict[int, str] = {}
    cursor = 0
    for group_name, variants in groups:
        for _ in variants:
            row_to_group[cursor] = str(group_name)
            cursor += 1

    for idx, (y_pos, v_label, val, err_lo, err_hi, color) in enumerate(rows):
        container = ax.errorbar(
            val,
            y_pos,
            xerr=np.array([[err_lo], [err_hi]]),
            fmt="o",
            color=color,
            ecolor=color,
            markersize=7.0,
            elinewidth=2.0,
            capsize=3.5,
            zorder=3,
        )
        g_name = row_to_group[idx]
        if g_name not in seen_groups:
            seen_groups.add(g_name)
            group_handles.append(container)
            group_labels.append(g_name)
        y_ticks.append(y_pos)
        y_labels.append(v_label)
        x_min_data = min(x_min_data, val - err_lo)
        x_max_data = max(x_max_data, val + err_hi)

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=15.0)
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylim(y_bottom, y_top_headroom)

    span = max(x_max_data - x_min_data, 0.1)
    if xlim is not None:
        ax.set_xlim(*xlim)
    else:
        ax.set_xlim(x_min_data - 0.14 * span, x_max_data + 0.50 * span)

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel, labelpad=10.0)
    cms_style.add_labels(ax, content=content, lumi_fb=lumi_fb, energy=energy)

    leg = ax.legend(
        group_handles,
        group_labels,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.975),
        fontsize=14.5,
        borderpad=0.35,
    )

    # Measure y-tick label widths and adjust left margin cleanly so labels + ylabel never clip.
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    fig_w_px = max(fig.bbox.width, 1.0)
    max_tick_w_px = max(
        (lbl.get_window_extent(renderer).width for lbl in ax.get_yticklabels()),
        default=0.0,
    )
    ylabel_w_px = ax.yaxis.label.get_window_extent(renderer).width
    needed_left = (max_tick_w_px + ylabel_w_px + 34.0) / fig_w_px
    if needed_left > fig.subplotpars.left:
        fig.subplots_adjust(left=min(max(needed_left, 0.16), 0.48))

    if xlim is None:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        leg_bbox = leg.get_window_extent(renderer)
        ax_bbox = ax.get_window_extent(renderer)
        leg_w_frac = (ax_bbox.x1 - leg_bbox.x0) / max(ax_bbox.width, 1.0)
        max_x_frac = max(0.35, 1.0 - leg_w_frac - 0.06)
        x_lo = x_min_data - 0.14 * span
        x_hi = x_lo + (x_max_data - x_lo) / max_x_frac
        ax.set_xlim(x_lo, x_hi)

    return fig, ax


def shape_by_score_bin(
    bin_edges: Sequence[float] | np.ndarray,
    shapes: Sequence[tuple[str, Sequence[float] | np.ndarray]],
    *,
    inclusive: tuple[str, Sequence[float] | np.ndarray] | Sequence[float] | np.ndarray | None = None,
    xlabel: str = r"$m_{\mathrm{SD}}$ [GeV]",
    ylabel: str = r"$(1/N)\,\mathrm{d}N/\mathrm{d}m_{\mathrm{SD}}$ [GeV$^{-1}$]",
    ratio_ylabel: str = "Bin / Incl.",
    content: str = "sim",
    energy: str = "13.6 TeV",
    logy: bool = False,
    ratio_ylim: tuple[float, float] = (0.4, 1.6),
    figsize: tuple[float, float] = (9.5, 9.5),
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Build a unit-normalised shape comparison across score bins with ratio-to-inclusive panel."""
    edges = np.asarray(bin_edges, dtype=float)
    if edges.ndim != 1 or edges.size < 2 or not np.all(np.diff(edges) > 0):
        raise ValueError("bin_edges must be strictly increasing with >= 2 edges.")
    nbins = edges.size - 1
    widths = np.diff(edges)
    if not shapes:
        raise ValueError("shapes must contain at least one (label, counts) entry.")

    cms_style.setup(n_colors=len(shapes))
    palette = cms_style.palette_for(len(shapes))

    raw_shapes: list[tuple[str, np.ndarray]] = []
    norm_shapes: list[tuple[str, np.ndarray]] = []
    for label, arr in shapes:
        vals = np.asarray(arr, dtype=float)
        if vals.shape != (nbins,):
            raise ValueError(f"Shape {label!r} shape {vals.shape} != ({nbins},).")
        if np.any(vals < 0):
            raise ValueError(f"Shape {label!r} contains negative values.")
        total = float(np.sum(vals))
        if total <= 0.0:
            raise ValueError(f"Shape {label!r} has non-positive integral.")
        raw_shapes.append((str(label), vals))
        norm_shapes.append((str(label), vals / (total * widths)))

    if inclusive is None:
        incl_label = "Inclusive"
        incl_raw = np.sum([v for _, v in raw_shapes], axis=0)
    elif isinstance(inclusive, tuple) and len(inclusive) == 2 and isinstance(inclusive[0], str):
        incl_label = inclusive[0]
        incl_raw = np.asarray(inclusive[1], dtype=float)
    else:
        incl_label = "Inclusive"
        incl_raw = np.asarray(inclusive, dtype=float)

    if incl_raw.shape != (nbins,) or float(np.sum(incl_raw)) <= 0.0:
        raise ValueError("Inclusive reference array must match nbins and have positive sum.")
    incl_norm = incl_raw / (float(np.sum(incl_raw)) * widths)

    fig = plt.figure(figsize=figsize)
    gs = fig.add_gridspec(2, 1, height_ratios=[3, 1], hspace=0.09)
    fig.subplots_adjust(left=0.15, right=0.96, top=0.92, bottom=0.10)
    ax_main = fig.add_subplot(gs[0])
    ax_ratio = fig.add_subplot(gs[1], sharex=ax_main)

    ax_main.stairs(
        incl_norm,
        edges,
        fill=False,
        color=cms_style.DATA_COLOR,
        linestyle="--",
        linewidth=2.4,
        label=incl_label,
        zorder=5,
    )
    ax_ratio.axhline(
        1.0,
        color=cms_style.DATA_COLOR,
        linestyle="--",
        linewidth=1.6,
        zorder=2,
    )

    peak_y = float(np.max(incl_norm))
    min_pos_y = float(np.min(incl_norm[incl_norm > 0.0]))
    safe_incl = np.where(incl_norm > 0.0, incl_norm, np.nan)
    for (lbl, density), color in zip(norm_shapes, palette):
        peak_y = max(peak_y, float(np.max(density)))
        pos_d = density[density > 0.0]
        if pos_d.size:
            min_pos_y = min(min_pos_y, float(np.min(pos_d)))
        ax_main.stairs(
            density,
            edges,
            fill=False,
            color=color,
            linewidth=2.3,
            label=lbl,
            zorder=4,
        )
        ratio = density / safe_incl
        ax_ratio.stairs(
            ratio,
            edges,
            fill=False,
            color=color,
            linewidth=2.2,
            zorder=3,
        )

    ax_main.set_xlim(float(edges[0]), float(edges[-1]))
    ax_ratio.set_xlim(float(edges[0]), float(edges[-1]))
    ax_ratio.set_ylim(*ratio_ylim)
    ax_main.set_ylabel(ylabel)
    ax_ratio.set_xlabel(xlabel)
    ax_ratio.set_ylabel(ratio_ylabel)
    _style_ratio_axes(ax_main, ax_ratio)

    if logy:
        ax_main.set_yscale("log")
        ax_main.set_ylim(max(min_pos_y * 0.4, 1e-6), peak_y * (10.0 ** 1.7))
    else:
        ax_main.set_ylim(0.0, peak_y * 1.48)

    # Unit-normalised figures carry ONLY the energy (lumi_fb=None).
    cms_style.add_labels(ax_main, content=content, lumi_fb=None, energy=energy)
    ax_main.legend(
        loc="upper right",
        bbox_to_anchor=(0.98, 0.975),
        fontsize=15.0,
        borderpad=0.35,
    )
    return fig, (ax_main, ax_ratio)


def heatmap(
    matrix: Sequence[Sequence[float]] | np.ndarray,
    xlabels: Sequence[str],
    ylabels: Sequence[str],
    *,
    xlabel: str,
    ylabel: str,
    cbar_label: str,
    annotate: bool = True,
    fmt: str = ".2f",
    vmin: float | None = None,
    vmax: float | None = None,
    content: str = "sim",
    lumi_fb: float | int | str | None = None,
    energy: str = "13.6 TeV",
    figsize: tuple[float, float] = (10.2, 8.8),
) -> tuple[Figure, tuple[Axes, Axes]]:
    """Build a CMS viridis 2D heatmap with equal-height colorbar and contrast-aware cell text."""
    mat = np.asarray(matrix, dtype=float)
    if mat.ndim != 2 or mat.shape[0] < 1 or mat.shape[1] < 1:
        raise ValueError("matrix must be a non-empty 2D array.")
    n_rows, n_cols = mat.shape
    if len(xlabels) != n_cols or len(ylabels) != n_rows:
        raise ValueError(
            f"Label lengths ({len(ylabels)}, {len(xlabels)}) must match matrix shape {mat.shape}."
        )

    cms_style.setup()
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(left=0.17, right=0.84, top=0.91, bottom=0.14)

    im = ax.imshow(
        mat,
        cmap=cms_style.SEQ_CMAP,
        vmin=vmin,
        vmax=vmax,
        origin="upper",
        aspect="auto",
        interpolation="nearest",
    )

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.22)
    cbar = fig.colorbar(im, cax=cax)
    cbar.set_label(cbar_label, fontsize=19.0, labelpad=10.0)
    cax.tick_params(direction="in", labelsize=16.0)

    ax.set_xticks(np.arange(n_cols))
    ax.set_xticklabels([str(lbl) for lbl in xlabels], fontsize=15.0)
    ax.set_yticks(np.arange(n_rows))
    ax.set_yticklabels([str(lbl) for lbl in ylabels], fontsize=15.0)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_minor_locator(NullLocator())

    # Reserve a clean white header strip inside the top of the frame for Private work text.
    header_rows = max(0.95, 0.14 * n_rows)
    ax.set_xlim(-0.5, n_cols - 0.5)
    ax.set_ylim(n_rows - 0.5, -0.5 - header_rows)

    if annotate:
        ann_size = 15.0 if max(n_rows, n_cols) <= 8 else cms_style.MIN_FONT_SIZE_PT
        for row_i in range(n_rows):
            for col_j in range(n_cols):
                val = float(mat[row_i, col_j])
                rgba = im.cmap(im.norm(val))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                txt_color = "white" if luminance < 0.45 else "black"
                ax.text(
                    col_j,
                    row_i,
                    format(val, fmt),
                    ha="center",
                    va="center",
                    fontsize=ann_size,
                    color=txt_color,
                    zorder=5,
                )

    ax.set_xlabel(xlabel, labelpad=8.0)
    ax.set_ylabel(ylabel, labelpad=8.0)
    # Luminosity label aligns strictly to main ax's right edge, never crossing onto the colorbar.
    cms_style.add_labels(ax, content=content, lumi_fb=lumi_fb, energy=energy)
    return fig, (ax, cax)


def training_curves(
    epochs: Sequence[float] | np.ndarray,
    train_loss: Sequence[float] | np.ndarray,
    val_loss: Sequence[float] | np.ndarray,
    *,
    decorr_train: Sequence[float] | np.ndarray | None = None,
    decorr_val: Sequence[float] | np.ndarray | None = None,
    best_epoch: float | None = None,
    xlabel: str = "Epoch",
    ylabel: str = "Classification loss",
    decorr_ylabel: str = "Decorrelation loss",
    content: str = "sim",
    lumi_fb: float | int | str | None = None,
    energy: str = "13.6 TeV",
    logy: bool = False,
    decorr_logy: bool = False,
    figsize: tuple[float, float] | None = None,
) -> tuple[Figure, Axes | tuple[Axes, Axes]]:
    """Build training and validation loss curves with optional decorrelation-loss lower panel."""
    ep = np.asarray(epochs, dtype=float)
    tr = np.asarray(train_loss, dtype=float)
    va = np.asarray(val_loss, dtype=float)
    if ep.ndim != 1 or tr.shape != ep.shape or va.shape != ep.shape or ep.size < 2:
        raise ValueError("epochs, train_loss, and val_loss must be matching 1D arrays (>= 2 pts).")

    has_decorr = decorr_train is not None or decorr_val is not None
    cms_style.setup(n_colors=6)

    if not has_decorr:
        fig, ax = plt.subplots(figsize=figsize or (9.5, 8.0))
        fig.subplots_adjust(left=0.145, right=0.96, top=0.915, bottom=0.125)
        ax_list = [ax]
    else:
        fig = plt.figure(figsize=figsize or (9.5, 9.5))
        gs = fig.add_gridspec(2, 1, height_ratios=[1.65, 1.0], hspace=0.09)
        fig.subplots_adjust(left=0.145, right=0.96, top=0.92, bottom=0.10)
        ax = fig.add_subplot(gs[0])
        ax_dec = fig.add_subplot(gs[1], sharex=ax)
        ax_list = [ax, ax_dec]

    ax.plot(
        ep,
        tr,
        color=cms_style.PETROFF6[0],
        linestyle="-",
        linewidth=2.4,
        label="Training",
        zorder=3,
    )
    ax.plot(
        ep,
        va,
        color=cms_style.PETROFF6[1],
        linestyle="--",
        linewidth=2.4,
        label="Validation",
        zorder=4,
    )
    y_vals = np.concatenate([tr, va])
    y_min, y_max = float(np.min(y_vals)), float(np.max(y_vals))
    if logy:
        ax.set_yscale("log")
        y_lo = max(y_min * 0.7, 1e-6)
        y_hi = y_max * 4.5
        y_line_top = y_max * 1.15
    else:
        span = max(y_max - y_min, 1e-3)
        y_lo = y_min - 0.08 * span
        y_hi = y_max + 0.42 * span
        y_line_top = y_max + 0.10 * span

    best_line = None
    if best_epoch is not None:
        (best_line,) = ax.plot(
            [float(best_epoch), float(best_epoch)],
            [y_lo, y_line_top],
            color=cms_style.BAND_GREY_DARK,
            linestyle=":",
            linewidth=1.8,
            label=f"Selected epoch ({int(round(best_epoch))})",
            zorder=2,
        )

    ax.set_ylim(y_lo, y_hi)

    ax.set_xlim(float(ep[0]), float(ep[-1]))
    ax.set_ylabel(ylabel)
    cms_style.add_labels(ax, content=content, lumi_fb=lumi_fb, energy=energy)
    leg = ax.legend(
        loc="upper right",
        bbox_to_anchor=(0.98, 0.975),
        fontsize=15.5,
        borderpad=0.35,
    )
    if best_line is not None:
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        leg_bbox = leg.get_window_extent(renderer)
        _, y_under_leg = ax.transData.inverted().transform((0.0, leg_bbox.y0 - 8.0))
        best_line.set_ydata([y_lo, min(y_line_top, float(y_under_leg))])

    if not has_decorr:
        ax.set_xlabel(xlabel)
        return fig, ax

    ax_dec = ax_list[1]
    dec_vals: list[np.ndarray] = []
    if decorr_train is not None:
        d_tr = np.asarray(decorr_train, dtype=float)
        if d_tr.shape != ep.shape:
            raise ValueError("decorr_train shape must match epochs.")
        ax_dec.plot(
            ep,
            d_tr,
            color=cms_style.PETROFF6[0],
            linestyle="-",
            linewidth=2.2,
            zorder=3,
        )
        dec_vals.append(d_tr)
    if decorr_val is not None:
        d_va = np.asarray(decorr_val, dtype=float)
        if d_va.shape != ep.shape:
            raise ValueError("decorr_val shape must match epochs.")
        ax_dec.plot(
            ep,
            d_va,
            color=cms_style.PETROFF6[1],
            linestyle="--",
            linewidth=2.2,
            zorder=4,
        )
        dec_vals.append(d_va)
    if best_epoch is not None:
        ax_dec.axvline(
            float(best_epoch),
            color=cms_style.BAND_GREY_DARK,
            linestyle=":",
            linewidth=1.8,
            zorder=2,
        )

    d_all = np.concatenate(dec_vals)
    d_min, d_max = float(np.min(d_all)), float(np.max(d_all))
    if decorr_logy:
        ax_dec.set_yscale("log")
        ax_dec.set_ylim(max(d_min * 0.7, 1e-6), d_max * 2.0)
    else:
        d_span = max(d_max - d_min, 1e-4)
        ax_dec.set_ylim(d_min - 0.10 * d_span, d_max + 0.18 * d_span)

    ax_dec.set_xlim(float(ep[0]), float(ep[-1]))
    ax_dec.set_xlabel(xlabel)
    ax_dec.set_ylabel(decorr_ylabel)
    _style_ratio_axes(ax, ax_dec)
    return fig, (ax, ax_dec)
