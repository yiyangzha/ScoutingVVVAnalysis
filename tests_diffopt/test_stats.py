"""Checks of vvv_diffopt.stats on synthetic templates (run with the ml-jax environment:
JAX_PLATFORMS=cpu python tests_diffopt/test_stats.py)."""

import sys
from decimal import Decimal, localcontext
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from vvv_diffopt import stats  # noqa: E402

EDGES = np.arange(20.0, 251.0, 10.0)
J = len(EDGES) - 1
CENTRES = 0.5 * (EDGES[:-1] + EDGES[1:])


def _templates(n_sr=2, signal_scale=1.0, sculpt=0.0):
    """Falling QCD with a smooth pass/fail ratio, a W-peak signal and backgrounds."""
    peak = np.exp(-0.5 * ((CENTRES - 85.0) / 10.0) ** 2)
    falling = 2.0e4 * np.exp(-CENTRES / 60.0)
    T = np.zeros((5, n_sr + 1, J))
    S2 = np.zeros_like(T)
    T[stats.QCD, 0] = falling
    for r in range(1, n_sr + 1):
        T[stats.QCD, r] = falling * 0.02 / r * np.exp(0.002 * (CENTRES - 100.0)) * (1.0 + sculpt * peak)
        T[stats.SIGNAL, r] = 30.0 * signal_scale * peak / r
        T[1, r] = 50.0 * np.exp(-CENTRES / 100.0)
        T[2, r] = 20.0 * peak
        T[3, r] = 40.0 * peak
    T[stats.SIGNAL, 0] = 5.0 * peak
    T[1:4, 0] = 500.0 * np.exp(-CENTRES / 80.0)
    S2[:] = T * 0.05  # MC weights 0.05
    return jnp.asarray(T), jnp.asarray(S2)


def _kappas(spec, n_sr):
    up = np.ones((len(spec.lnn_names), 5, n_sr + 1, J))
    down = np.ones_like(up)
    up[0, :4] = 1.016  # lumi
    down[0, :4] = 1.0 / 1.016
    up[1, 1:4] = 1.10  # one background normalisation
    down[1, 1:4] = 0.90
    return jnp.asarray(up), jnp.asarray(down)


def test_asimov_and_gradient():
    n_sr = 2
    spec = stats.ModelSpec(n_regions=n_sr + 1, n_bins=J, tfmc_order=2, lnn_names=("lumi", "bkg"))
    T, S2 = _templates(n_sr)
    up, down = _kappas(spec, n_sr)

    def z_of(T):
        inp = stats.prepare_inputs(spec, T, S2, up, down, jnp.asarray(EDGES))
        fixed = jax.tree_util.tree_map(jax.lax.stop_gradient, inp)
        z, ok = stats.significance(spec, inp, fixed)
        return z, ok

    (z, ok) = jax.jit(z_of)(T)
    assert bool(ok), "the mu = 0 fit did not converge"
    assert 0.5 < float(z) < 50.0, float(z)
    g = jax.jit(jax.grad(lambda T: z_of(T)[0]))(T)
    assert np.all(np.isfinite(np.asarray(g)))
    # more signal in SR1 -> larger Z; the gradient on the SR1 signal peak bins is positive
    assert float(g[stats.SIGNAL, 1, 6]) > 0.0
    # finite-difference check of one derivative
    eps = 1e-3 * float(T[stats.SIGNAL, 1, 6])
    z_up, _ = jax.jit(z_of)(T.at[stats.SIGNAL, 1, 6].add(eps))
    fd = (float(z_up) - float(z)) / eps
    assert abs(fd - float(g[stats.SIGNAL, 1, 6])) < 0.05 * abs(fd) + 1e-6, (fd, float(g[stats.SIGNAL, 1, 6]))
    print(f"Z_A = {float(z):.4f}, dZ/dS(SR1, bin 6) = {float(g[stats.SIGNAL, 1, 6]):.3e} (finite difference {fd:.3e})")


def test_spurious_signal():
    n_sr = 2
    spec = stats.ModelSpec(n_regions=n_sr + 1, n_bins=J, tfmc_order=2, lnn_names=("lumi", "bkg"))
    up, down = _kappas(spec, n_sr)
    out = {}
    for sculpt in (0.0, 0.3):
        T, S2 = _templates(n_sr, sculpt=sculpt)
        inp = stats.prepare_inputs(spec, T, S2, up, down, jnp.asarray(EDGES))
        truth = T[1:4].sum(axis=0) + T[stats.QCD]
        sigma = jnp.sqrt(S2[stats.QCD]).at[0].set(0.0)
        z, mu, ok, deviance = jax.jit(
            lambda i, t, s: stats.spurious_signal(spec, i, i, t, t, s, return_deviance=True)
        )(inp, truth, sigma)
        assert bool(ok)
        assert np.isfinite(deviance) and float(deviance) >= 0.0
        out[sculpt] = (float(z), float(mu), float(deviance))
    print(f"spurious signal: smooth QCD Z={out[0.0][0]:.3f} mu={out[0.0][1]:.3f}; sculpted QCD Z={out[0.3][0]:.3f} "
          f"mu={out[0.3][1]:.3f}")
    assert abs(out[0.0][0]) < 1.0
    assert out[0.3][0] > 2.0
    assert out[0.3][2] > out[0.0][2]
    print(f"background-only saturated deviance: {out[0.0][2]:.3g} (smooth), {out[0.3][2]:.3g} (sculpted)")


def test_dynamic_mc_variance():
    spec = stats.ModelSpec(n_regions=2, n_bins=3, tfmc_order=0, lnn_names=("norm",))
    shape = (5, 2, 3)
    t = jnp.ones(shape).at[2].set(-2).at[3].set(0).at[0, :, 2].set(0)
    # Top is the only active background. Its variance vanishes in bin 1. In
    # bin 2 signal has zero nominal yield despite its positive sumw2.
    s2 = jnp.zeros(shape).at[0].set(9).at[1].set(16).at[1, :, 1].set(0)
    s2 = s2.at[2].set(400).at[3].set(500).at[4].set(100)
    up = jnp.ones((1, *shape)).at[0, 0].set(2.0).at[0, 1].set(1.5)
    inp = stats.prepare_inputs(spec, t, s2, up, 1.0 / up, jnp.arange(4))
    offsets, _ = stats.param_layout(spec)
    beta = slice(*offsets["beta"])

    def params(mu, theta):
        return stats.nominal_params(spec, mu).at[offsets["theta"][0]].set(theta)

    def shift(mu, theta, extra=None):
        p = params(mu, theta)
        with_error, _, _ = stats.predict(spec, inp, p.at[beta].set(1.0), extra)
        nominal, _, _ = stats.predict(spec, inp, p, extra)
        return with_error - nominal

    np.testing.assert_allclose(inp["sigma_mc"], [[5, 0, 4], [5, 0, 4]])
    for mu in (0.0, 1.0, -0.5):
        for theta in (-1.0, 0.0, 1.0):
            top = 4.0 * 1.5 ** theta
            signal = 3.0 * mu * 2.0 ** theta
            expected = np.array([[np.hypot(3 * mu, 4), 0.0, 4], [np.hypot(signal, top), 0.0, top]])
            actual = shift(mu, theta)
            np.testing.assert_allclose(actual, expected, atol=1e-12)
            extra = jnp.array([[0., 0., 0.], [2., 2., 2.]])
            combined = np.hypot(expected, extra)
            np.testing.assert_allclose(shift(mu, theta, extra), combined, atol=1e-12)
            # With zero observed counts the NLL change is the rate shift plus the Gaussian penalty.
            p = params(mu, theta)
            observations = jnp.zeros((2, 3))
            delta = (stats.nll(spec, inp, p.at[beta].set(1.0), observations, extra)
                     - stats.nll(spec, inp, p, observations, extra))
            np.testing.assert_allclose(delta, combined.sum() + combined.size / 2)
    derivative = jax.grad(lambda mu: shift(mu, 1.0)[1, 0])(1.0)
    np.testing.assert_allclose(derivative, 36.0 / np.sqrt(72.0))
    print("BB-lite sigma at mu=0/1: 4/5 (nominal), 6/sqrt(72) (theta=+1)")


def test_release_signal_from_background_fit():
    bins = 9
    spec = stats.ModelSpec(2, bins, 1, ())
    x = jnp.linspace(-1.0, 1.0, bins)
    t = jnp.ones((5, 2, bins)).at[4, 0].set(1000 * jnp.exp(-0.2 * x))
    t = t.at[4, 1].set(0.12 * t[4, 0]).at[0, 0].set(0.0)
    t = t.at[0, 1].set(2 + 6 * jnp.exp(-20 * x ** 2))
    s2 = t / 100
    kup = jnp.ones((0, *t.shape))
    inp = stats.prepare_inputs(spec, t, s2, kup, kup, jnp.arange(bins + 1))
    # Inject large background shifts and both interior and exterior signal strengths.
    injected = stats.nominal_params(spec, 0.0)
    offsets, _ = stats.param_layout(spec)
    injected = injected.at[slice(*offsets["u"])].set(jnp.log(8.0) + x ** 2 / 2)
    injected = injected.at[slice(*offsets["v"])].set(jnp.log(0.7))
    sigma = jnp.sqrt(s2[stats.QCD]).at[0].set(0.0)
    run = jax.jit(
        lambda model, y, s: stats.spurious_signal(spec, model, model, y, y, s,
                                                 return_deviance=True, return_fit_status=True)
    )
    paired = jax.jit(lambda model, y, s: stats.spurious_signal(spec, model, model, y, y, s,
                     return_deviance=True, return_fit_status=True, paired=True))
    for injection, optimum in ((-2.5, -2.5), (-20.0, -5.0), (25.0, 10.0)):
        truth, _, _ = stats.predict(spec, inp, injected.at[0].set(injection))
        z, mu, ok, deviance, flags = run(inp, truth, sigma)
        paired_z, paired_mu, paired_ok, paired_dev, paired_flags = paired(inp, truth, sigma)
        assert bool(paired_ok) and bool(paired_flags["spurious_paired_search_ok"]) and bool(paired_flags["spurious_order_ok"])
        np.testing.assert_allclose([paired_z, paired_mu, paired_dev], [z, mu, deviance], rtol=2e-5, atol=3e-5)
        assert bool(ok) and bool(flags["spurious_null_fit_ok"]) and bool(flags["spurious_free_fit_ok"])
        assert bool(flags["spurious_order_ok"]) and not bool(flags["spurious_order_repair_attempted"])
        np.testing.assert_allclose(flags["spurious_raw_q"], z ** 2, atol=1e-10)
        assert bool(flags["spurious_mu_at_bound"]) == (optimum != injection)
        assert bool(flags["spurious_boundary_checked"]) == (optimum != injection)
        assert not bool(flags["spurious_reverse_null_improved"]) or bool(flags["spurious_boundary_improved"])
        np.testing.assert_allclose(mu, optimum, atol=2e-4, rtol=0)
        assert np.sign(z) == np.sign(injection)
        if optimum == injection:
            # Saturation at the injected solution gives exactly zero alternative NLL.
            np.testing.assert_allclose(z ** 2, deviance, atol=3e-9, rtol=0)
        else:
            # Independent fixed-boundary profiling verifies the rate, the NLL and the KKT sign.
            at_edge, edge_nll, edge_ok = jax.jit(lambda y: stats.minimise(
                spec, inp, y, stats.nominal_params(spec, optimum), fixed_mu=optimum, extra_sigma=sigma))(truth)
            assert bool(edge_ok)
            score = jax.grad(lambda v: stats.nll(spec, inp, at_edge.at[0].set(v), truth, sigma))(optimum)
            assert float(score) > 0.0 if injection < optimum else float(score) < 0.0
            np.testing.assert_allclose(z ** 2, deviance - 2 * edge_nll, atol=5e-9, rtol=0)
        print(f"Injected mu={injection:g}, constrained fit mu={float(mu):.7g}, Z_spur={float(z):.5g}")


def test_inverted_likelihood_is_invalid():
    # Rounding near equality is distinct from a materially worse free fit.
    assert bool(stats._nested_nll(30000.0, np.nextafter(30000.0, np.inf)))
    assert not bool(stats._nested_nll(30000.0, 30000.00001))
    assert not bool(stats._nested_nll(30000.0, np.inf))
    spec = stats.ModelSpec(2, J, 2, ("lumi", "bkg"))
    t, s2 = _templates(n_sr=1)
    up, down = _kappas(spec, 1)
    inp = stats.prepare_inputs(spec, t, s2, up, down, jnp.asarray(EDGES))
    y = stats.asimov_data(spec, inp, mu=0.0)
    sigma = jnp.zeros_like(y)

    def reported_fit(spec, inp, data, start, fixed_mu=None, extra_sigma=None, **kwargs):
        # Isolate the acceptance rule: both fits report success, even after retry,
        # but the free solution is worse than the feasible mu=0 point.
        p = stats.nominal_params(spec, 1.0 if fixed_mu is None else fixed_mu)
        return p, stats.nll(spec, inp, p, data, extra_sigma), jnp.array(True)

    with patch.object(stats, "minimise", reported_fit):
        z, _, ok, flags = stats.spurious_signal(spec, inp, inp, y, y, sigma, return_fit_status=True)
    assert bool(flags["spurious_order_repair_attempted"])
    assert bool(flags["spurious_null_fit_ok"]) and bool(flags["spurious_free_fit_ok"])
    assert not bool(ok) and not bool(flags["spurious_order_ok"])
    assert float(flags["spurious_raw_q"]) < 0 and np.isnan(float(z))


def test_paired_basin_exchange():
    # The fitted null releases to a higher local basin. Only a bounded cold start from
    # the lower endpoint enters the lower basin; reverse profiling then lowers the null.
    nominal = jnp.zeros(2)

    def fixed(p, mu):
        low = p[1] == 2
        q = jnp.array([mu, jnp.where(low, 2., 1.)])
        return q, jnp.where(low, 12., 100.), jnp.asarray(True)

    def bounded(p, accept_low):
        low = ((p[0] == -5.) & (p[1] == 0.)) | (p[1] == 2.)
        q = jnp.array([-5., jnp.where(low, 2., 1.)])
        return q, jnp.where(low, 10., 99.), ~low | accept_low

    def search(acceptable):
        return stats._paired_spurious_profiles(fixed, lambda p: bounded(p, acceptable), nominal, 0)

    null, signal, checks = jax.jit(search)(True)
    assert float(null[1]) == 12.0 and float(signal[1]) == 10.0
    assert bool(null[2]) and bool(signal[2]) and bool(checks["spurious_paired_search_ok"])
    _, signal, checks = jax.jit(search)(False)
    assert float(signal[1]) == 99.0 and not bool(checks["spurious_paired_search_ok"])


def test_high_yield_poisson_fit():
    # With one free pass/fail ratio and one free total in each mass bin, the background
    # fit has a closed-form optimum. A saturated-relative NLL resolves sub-event differences.
    bins = 5
    spec = stats.ModelSpec(2, bins, 0, ())
    t = jnp.zeros((5, 2, bins)).at[4, 0].set(1e12).at[4, 1].set(1e11)
    t = t.at[0, 1].set(1e4)
    s2 = jnp.zeros_like(t).at[4].set(t[4])
    kappa = jnp.ones((0, *t.shape))
    inp = stats.prepare_inputs(spec, t, s2, kappa, kappa, jnp.arange(bins + 1))
    params = stats.nominal_params(spec, 0.0)
    mean = stats.asimov_data(spec, inp, 0.0)
    near = mean.at[1, 2].add(0.5)
    small = stats.nll(spec, inp, params, near)
    np.testing.assert_allclose(small, 0.5 ** 2 / (2e11), rtol=1e-10, atol=0)
    assert np.isinf(stats.nll(spec, inp, params.at[0].set(-2e7), near))

    shifts = jnp.array([-100000., -60000., 0., 80000., 130000.])
    data = mean.at[1].add(shifts).at[0].add(30000.)
    fit = jax.jit(lambda d: stats.minimise(spec, inp, d, params, fixed_mu=0.0))
    best, value, ok = fit(data)
    assert bool(ok), value
    # Compute the exact optimum and Poisson likelihood ratio at 50 decimal digits.
    with localcontext() as context:
        context.prec = 50
        fail, passed = [[Decimal.from_float(float(y)) for y in row] for row in data]
        ratio = sum(passed) / sum(fail)
        expected = Decimal(0)
        for f, a in zip(fail, passed):
            fitted_fail = (f + a) / (1 + ratio)
            for observed, predicted in ((f, fitted_fail), (a, ratio * fitted_fail)):
                expected += predicted - observed - observed * (predicted / observed).ln()
    np.testing.assert_allclose(value, float(expected), rtol=1e-7, atol=1e-10)
    assert np.isfinite(np.asarray(best)).all()
    print(f"High-yield profile NLL {float(value):.10g}, analytic {float(expected):.10g}, "
          f"half-event NLL {float(small):.8g}")


if __name__ == "__main__":
    test_asimov_and_gradient()
    test_spurious_signal()
    test_dynamic_mc_variance()
    test_release_signal_from_background_fit()
    test_inverted_likelihood_is_invalid()
    test_paired_basin_exchange()
    test_high_yield_poisson_fit()
    print("all passed")
