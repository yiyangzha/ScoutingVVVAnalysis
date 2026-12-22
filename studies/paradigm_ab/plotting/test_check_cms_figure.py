"""Unit tests for the CMS figure compliance checker, style utilities, and figure templates."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

_WORK_ROOT = Path(__file__).resolve().parent.parent
if str(_WORK_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORK_ROOT))

from plotting import check_cms_figure, cms_figs, cms_style  # noqa: E402


def _make_valid_base_figure(
    content: str = "sim",
    lumi_fb: float | int | str | None = "255.8",
) -> tuple[plt.Figure, plt.Axes]:
    """Create a minimal compliant CMS figure for single-rule violation tests."""
    cms_style.setup()
    fig, ax = plt.subplots(figsize=(9.5, 8.2))
    fig.subplots_adjust(left=0.14, right=0.96, top=0.91, bottom=0.12)
    x = np.linspace(0.0, 1.0, 20)
    ax.plot(x, 0.2 + 0.6 * x, color=cms_style.PETROFF6[0], linewidth=2.2, label="Baseline")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.25)
    ax.set_xlabel(r"$x_{\mathrm{var}}$ [GeV]")
    ax.set_ylabel("Arbitrary units")
    cms_style.add_labels(ax, content=content, lumi_fb=lumi_fb, energy="13.6 TeV")
    ax.legend(loc="lower right", fontsize=16.0)
    return fig, ax


@pytest.fixture(autouse=True)
def _close_figures_after_test():
    yield
    plt.close("all")


def test_valid_base_figure_passes() -> None:
    fig, _ = _make_valid_base_figure()
    assert check_cms_figure.check(fig) == []


def test_missing_private_label_fails() -> None:
    fig, ax = _make_valid_base_figure()
    for txt in list(ax.texts):
        if "Private work" in txt.get_text():
            txt.remove()
    violations = check_cms_figure.check(fig)
    assert any("Private work" in v for v in violations)


def test_duplicate_private_label_fails() -> None:
    fig, ax = _make_valid_base_figure()
    ax.text(
        0.04,
        0.82,
        "Private work (CMS simulation)",
        transform=ax.transAxes,
        fontstyle="italic",
        fontfamily="TeX Gyre Heros",
        fontsize=18.0,
    )
    violations = check_cms_figure.check(fig)
    assert any("Expected exactly 1 Private work" in v for v in violations)


def test_public_cms_label_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    for txt in list(ax.texts):
        if "Private work" in txt.get_text():
            txt.set_text("CMS Preliminary")
    violations = check_cms_figure.check(fig)
    assert any("Forbidden public CMS label" in v for v in violations)


def test_non_italic_private_label_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    for txt in ax.texts:
        if "Private work" in txt.get_text():
            txt.set_fontstyle("normal")
    violations = check_cms_figure.check(fig)
    assert any("italic" in v.lower() for v in violations)


def test_wrong_font_family_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    for txt in ax.texts:
        if "Private work" in txt.get_text():
            txt.set_fontfamily("DejaVu Sans")
    violations = check_cms_figure.check(fig)
    assert any("TeX Gyre Heros" in v for v in violations)


def test_out_of_frame_private_label_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    for txt in ax.texts:
        if "Private work" in txt.get_text():
            txt.set_transform(ax.transAxes)
            txt.set_position((0.0, 1.03))
            txt.set_verticalalignment("bottom")
    violations = check_cms_figure.check(fig)
    assert any("inside the main axes frame" in v for v in violations)


def test_missing_lumi_label_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    for txt in list(ax.texts):
        if "TeV" in txt.get_text():
            txt.remove()
    violations = check_cms_figure.check(fig)
    assert any("luminosity/energy label" in v for v in violations)


def test_malformed_lumi_label_with_L_or_sqrt_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    for txt in ax.texts:
        if "TeV" in txt.get_text():
            txt.set_text(r"$L = 255.8\ \mathrm{fb}^{-1}$ ($\sqrt{s}=13.6$ TeV)")
    violations = check_cms_figure.check(fig)
    assert any("luminosity/energy label" in v for v in violations)


def test_misplaced_lumi_label_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    for txt in ax.texts:
        if "TeV" in txt.get_text():
            txt.set_transform(ax.transAxes)
            txt.set_position((0.55, 0.50))
    violations = check_cms_figure.check(fig)
    assert any("above the main axes" in v for v in violations)


@pytest.mark.parametrize("missing_side", ["top", "right", "bottom", "left"])
def test_missing_ticks_on_any_side_rejected(missing_side: str) -> None:
    fig, ax = _make_valid_base_figure()
    ax.tick_params(**{missing_side: False})
    violations = check_cms_figure.check(fig)
    assert any(f"Missing tick marks on {missing_side}" in v for v in violations)


def test_outward_ticks_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    ax.tick_params(direction="out")
    violations = check_cms_figure.check(fig)
    assert any("must point inward" in v for v in violations)


def test_visible_grid_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    ax.grid(True)
    violations = check_cms_figure.check(fig)
    assert any("Grid lines must not be visible" in v for v in violations)


def test_disallowed_line_color_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    ax.plot([0.1, 0.9], [0.9, 0.3], color="#00ff00", linewidth=2.0)
    violations = check_cms_figure.check(fig)
    assert any("Disallowed colour" in v for v in violations)


def test_disallowed_patch_color_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    ax.axvspan(0.2, 0.4, facecolor="#ff00aa", alpha=0.4)
    violations = check_cms_figure.check(fig)
    assert any("Disallowed colour" in v for v in violations)


def test_disallowed_colormap_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    arr = np.arange(9, dtype=float).reshape(3, 3)
    ax.imshow(arr, cmap="plasma", extent=(0.2, 0.8, 0.2, 0.8), aspect="auto")
    violations = check_cms_figure.check(fig)
    assert any("must use 'viridis'" in v for v in violations)


def test_undersized_font_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    ax.set_xlabel(r"$x_{\mathrm{var}}$ [GeV]", fontsize=10.0)
    violations = check_cms_figure.check(fig)
    assert any("below minimum" in v for v in violations)


def test_overlapping_texts_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    ax.text(
        0.04,
        0.95,
        "Colliding annotation",
        transform=ax.transAxes,
        fontfamily="TeX Gyre Heros",
        fontsize=18.0,
    )
    violations = check_cms_figure.check(fig)
    assert any("Overlapping boxes" in v for v in violations)


def test_out_of_canvas_text_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    ax.text(
        1.03,
        0.50,
        "Clipped right-edge text",
        transform=ax.transAxes,
        fontfamily="TeX Gyre Heros",
        fontsize=18.0,
    )
    violations = check_cms_figure.check(fig)
    assert any("outside figure canvas" in v for v in violations)


def test_empty_axis_labels_rejected() -> None:
    fig, ax = _make_valid_base_figure()
    ax.set_xlabel("")
    ax.set_ylabel("")
    violations = check_cms_figure.check(fig)
    assert any("empty x-axis label" in v for v in violations)
    assert any("empty y-axis label" in v for v in violations)


def test_save_refuses_noncompliant_and_existing_files(tmp_path: Path) -> None:
    bad_fig, bad_ax = _make_valid_base_figure()
    bad_ax.grid(True)
    stem = tmp_path / "sample.fig"
    with pytest.raises(cms_style.CMSFigureComplianceError):
        cms_style.save(bad_fig, stem, {"purpose": "unit_test"})
    assert not (tmp_path / "sample.fig.pdf").exists()
    assert not (tmp_path / "sample.fig.png").exists()
    assert not (tmp_path / "sample.fig.json").exists()

    good_fig, _ = _make_valid_base_figure()
    out = cms_style.save(good_fig, stem, {"purpose": "unit_test", "seed": 42})
    assert out["pdf"].is_file()
    assert out["png"].is_file()
    assert out["json"].is_file()
    meta = json.loads(out["json"].read_text(encoding="utf-8"))
    assert meta["compliance_check"]["passed"] is True
    assert meta["provenance"]["purpose"] == "unit_test"

    with pytest.raises(FileExistsError):
        cms_style.save(good_fig, stem, {"purpose": "overwrite_attempt"})


def test_all_templates_pass_checker_and_blinding_is_strict() -> None:
    rng = np.random.default_rng(7)
    edges_fixed = np.linspace(20.0, 220.0, 21)
    centers = 0.5 * (edges_fixed[:-1] + edges_fixed[1:])
    qcd = 900.0 * np.exp(-(centers - 20.0) / 70.0)
    top = 120.0 * np.exp(-0.5 * ((centers - 172.0) / 18.0) ** 2)
    sig = 95.0 * np.exp(-0.5 * ((centers - 85.0) / 10.0) ** 2)
    data = rng.poisson(qcd + top).astype(float)
    # Poison the blinded [50, 150] GeV window with extreme values to verify exclusion.
    blind_mask = (edges_fixed[1:] > 50.0) & (edges_fixed[:-1] < 150.0)
    data[blind_mask] = 1e9

    fig1, (ax1_main, ax1_rat) = cms_figs.stack_with_ratio(
        edges_fixed,
        [("Top", top), ("QCD multijet", qcd)],
        data,
        signal=(r"Signal ($\times 10$)", sig),
        blind_range=(50.0, 150.0),
        lumi_fb="2.75",
    )
    assert check_cms_figure.check(fig1) == []
    # Verify blinded sentinel values never entered any plotted Line2D coordinates.
    for ax in (ax1_main, ax1_rat):
        for line in ax.lines:
            ydata = np.asarray(line.get_ydata(), dtype=float)
            assert not np.any(ydata > 1e6)

    # Variable binning check (horizontal + vertical bars).
    edges_var = np.array([20.0, 35.0, 50.0, 80.0, 120.0, 150.0, 185.0, 220.0])
    qcd_v = np.array([1200.0, 950.0, 700.0, 480.0, 280.0, 170.0, 95.0])
    data_v = rng.poisson(qcd_v).astype(float)
    fig1_var, _ = cms_figs.stack_with_ratio(
        edges_var,
        [("QCD multijet", qcd_v)],
        data_v,
        blind_range=(50.0, 150.0),
        lumi_fb="2.75",
    )
    assert check_cms_figure.check(fig1_var) == []

    # ROC curves
    s_eff = np.linspace(0.05, 0.98, 40)
    b_eff_1 = np.clip(0.002 * np.exp(5.2 * s_eff) / np.exp(5.2), 1e-4, 1.0)
    b_eff_2 = np.clip(0.008 * np.exp(4.8 * s_eff) / np.exp(4.8), 1e-4, 1.0)
    fig2, _ = cms_figs.roc_curves(
        [
            {"label": "Classifier A", "sig_eff": s_eff, "bkg_eff": b_eff_1, "bkg_eff_err": 0.15 * b_eff_1},
            {"label": "Classifier B", "sig_eff": s_eff, "bkg_eff": b_eff_2},
        ],
        lumi_fb="255.8",
    )
    assert check_cms_figure.check(fig2) == []

    # OFAT effects
    fig3, _ = cms_figs.ofat_effects(
        [
            ("Model", [("GBDT A", 0.12, 0.04), ("Transformer B", 0.25, 0.05)]),
            ("Target", [("Multi-class", -0.05, 0.04), ("Topology split", 0.18, 0.04)]),
        ],
        lumi_fb="255.8",
    )
    assert check_cms_figure.check(fig3) == []

    # Shape by score bin
    fig4, _ = cms_figs.shape_by_score_bin(
        edges_fixed,
        [
            ("Score bin 1", qcd * 1.1),
            ("Score bin 2", qcd * np.exp(-0.002 * centers)),
            ("Score bin 3", qcd * np.exp(-0.004 * centers)),
        ],
    )
    assert check_cms_figure.check(fig4) == []

    # Heatmap
    mat = np.eye(4) * 0.7 + 0.075
    lbls = ["C1", "C2", "C3", "C4"]
    fig5, _ = cms_figs.heatmap(
        mat,
        lbls,
        lbls,
        xlabel="Reconstructed category",
        ylabel="Generated category",
        cbar_label="Fraction",
        lumi_fb="255.8",
    )
    assert check_cms_figure.check(fig5) == []

    # Training curves (1-panel and 2-panel)
    ep = np.arange(1, 21)
    tr = 0.7 * np.exp(-ep / 7.0) + 0.22
    va = 0.72 * np.exp(-ep / 7.5) + 0.24
    fig6_1p, _ = cms_figs.training_curves(ep, tr, va, best_epoch=16)
    assert check_cms_figure.check(fig6_1p) == []

    d_tr = 0.08 * np.exp(-ep / 5.0) + 0.005
    d_va = 0.085 * np.exp(-ep / 5.2) + 0.006
    fig6_2p, _ = cms_figs.training_curves(
        ep,
        tr,
        va,
        decorr_train=d_tr,
        decorr_val=d_va,
        best_epoch=16,
    )
    assert check_cms_figure.check(fig6_2p) == []


def test_gallery_figures_all_pass(tmp_path: Path) -> None:
    from plotting import make_style_gallery

    out_dir = tmp_path / "gallery_test"
    items = make_style_gallery.build_gallery(out_dir)
    assert len(items) == 6
    for item in items:
        png_path = Path(item["png"])
        stem = png_path.with_suffix("")
        pdf_path = Path(f"{stem}.pdf")
        json_path = Path(f"{stem}.json")
        assert png_path.is_file()
        assert pdf_path.is_file()
        assert json_path.is_file()
        meta = json.loads(json_path.read_text(encoding="utf-8"))
        assert meta["compliance_check"]["passed"] is True
        assert meta["compliance_check"]["violations"] == []
