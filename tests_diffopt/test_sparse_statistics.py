"""Regression checks for empty mass bins, missing support and inactive nuisances."""

import jax
import jax.numpy as jnp
import numpy as np

from vvv_diffopt import objective, stats


def test_tf_mask_and_support():
    # Extrapolating this TF in the nineteen excluded bins overflows an exponential.
    # The four fitted bins have the same polynomial and derivatives as a compact fit.
    x = jnp.arange(23) * (2.0 / 3.0) - 1.0
    passed = jnp.zeros(23).at[:4].set(jnp.array([25.0, 0.25, 0.25, 25.0]))
    fail = jnp.zeros(23).at[:4].set(50.0)

    def fit(a, f, centres):
        shape, _ = stats.fit_tfmc(a, a / 10, f, f / 10, centres, f > 0, 2)
        return shape[:4].sum()

    value_grad = jax.jit(jax.value_and_grad(fit))
    value, grad = value_grad(passed, fail, x)
    ref, ref_grad = value_grad(passed[:4], fail[:4], x[:4])
    np.testing.assert_allclose(value, ref)
    np.testing.assert_allclose(grad[:4], ref_grad)
    np.testing.assert_array_equal(grad[4:], 0.0)
    assert np.isnan(value_grad(passed[:3], fail[:3], x[:3])[0])  # no fit degrees of freedom


def test_sparse_objective():
    p, r, bins, members = 5, 3, 8, 118
    layout = objective.Layout(r, bins, p, members, (), (2, 3, 4), True, 2.0)
    processes = {"samples_of": {i: [str(i)] for i in range(p)}, "sample_index_of": {i: [i] for i in range(p)},
                 "theory_processes": (0, 1, 2, 3)}
    setup = dict(process_info=processes, xsec_unc={str(i): 0.08 for i in range(p)}, min_region_events=10,
                 lumi_unc=0.02, trigger_unc=0.02, nuisances=("mcnorm", "xsec", "pileup", "theory_pdf"),
                 tfmc_order=2, edges=jnp.arange(bins + 1), lambda_spur=1, clip_kappas=True)
    x = jnp.linspace(-1., 1., bins)
    t = jnp.ones((p, r, bins)) * 8
    t = t.at[0, 1].set(1 + 3 * jnp.exp(-10 * (x - 0.25) ** 2))
    t = t.at[4, 0].set(40 * jnp.exp(-x / 3))
    t = t.at[4, 1].set(10 * jnp.exp(-x / 4) + 0.2 * jnp.cos(6 * x))
    t = t.at[4, 2].set(5 * jnp.exp(-x / 4))
    t = t.at[:4, 1, 3].set(0.0)
    # Identical PDF members have zero spread. One SR has an empty loose VV shape
    # despite a nonempty box, so the card keeps the original box and its sumw2.
    win = t[:, :, 2:5].sum(axis=2)
    ratios = jnp.broadcast_to(win[:, :, None], (p, r, members))
    st = dict(T=t, S2=t / 10, Ts=t, TL=(t[2, 1:] * 2).at[1].set(0),
              S2L=(t[2, 1:] / 5).at[1].set(0), Ywin=ratios, Y2win=ratios / 10,
              Yjet=jnp.zeros((0, p, r)), Y2jet=jnp.zeros((0, p, r)))
    _, _, t_smooth, v_smooth = objective.build(st, layout, setup)
    np.testing.assert_array_equal(t_smooth[2, 2], t[2, 2])
    np.testing.assert_array_equal(v_smooth[2, 2], st["S2"][2, 2])
    np.testing.assert_allclose(v_smooth[2, 1], st["S2L"][0] / 4)
    loss = jax.jit(jax.value_and_grad(lambda s: objective.objective(s, layout, setup), has_aux=True))
    (value, aux), grad = loss(st)
    assert np.isfinite(value) and bool(aux["fit_ok"])
    for key, g in grad.items():
        assert np.isfinite(g).all(), key

    def check_invalid(st, flag):
        (_, aux), _ = loss(st)
        assert not bool(aux["fit_ok"]) and not bool(aux[flag]), flag

    # An active process needs an inclusive window for the enabled variations.
    check_invalid(dict(st, T=t.at[1, :, 2:5].set(0)), "nuisance_inputs_ok")
    check_invalid(dict(st, Ywin=ratios.at[1, :, 0].set(0)), "nuisance_inputs_ok")
    check_invalid(dict(st, T=t.at[4, 2].set(0)), "qcd_regions_ok")
    check_invalid(dict(st, T=t.at[4, 1:, 3:].set(0)), "tfmc_ok")


if __name__ == "__main__":
    test_tf_mask_and_support()
    test_sparse_objective()
    print("Sparse-template gradient, masking, smoothing and fit-validity checks passed")
