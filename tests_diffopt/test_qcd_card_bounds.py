"""Verify card-equivalent QCD modes, finite parameter supports and active rate limits."""

import jax
import jax.numpy as jnp
import numpy as np

from vvv_diffopt import stats


def main():
    edges = np.asarray([20., 40., 60., 90., 140., 200.])
    x = np.asarray([-1., -.71, -.38, .11, 1.])
    fail = np.asarray([900., 820., 760., 650., 520.])
    passing = fail * np.exp(-4. - .2 * x + .1 * x ** 2)
    qcd = jnp.asarray([fail, passing * .64, passing * .36])
    t = jnp.zeros((len(stats.PROCESSES), 3, 5)).at[stats.QCD].set(qcd).at[1].set(40.)
    variance = jnp.zeros_like(t).at[stats.QCD].set(t[stats.QCD])
    kappas = jnp.empty((0, *t.shape))
    bounded = stats.ModelSpec(3, 5, 2, (), qcd_bounds=True)
    legacy = stats.ModelSpec(3, 5, 2, ())
    fit = stats.prepare_inputs(bounded, t, variance, kappas, kappas, edges)
    previous = stats.prepare_inputs(legacy, t, variance, kappas, kappas, edges)
    assert bool(fit["tfmc_ok"])
    np.testing.assert_allclose(stats.asimov_data(bounded, fit), stats.asimov_data(legacy, previous))

    mass = np.asarray(fit["x"])
    design = np.vander(mass, 3, increasing=True)
    _, beta = stats.fit_tfmc(passing, passing, fail, fail, mass, np.ones(len(fail), bool), 2)
    ratio = passing / fail
    ratio_variance = (passing + ratio ** 2 * fail) / fail ** 2
    jacobian = design * (np.exp(design @ beta) / np.sqrt(ratio_variance))[:, None]
    covariance = np.linalg.inv(jacobian.T @ jacobian)[1:, 1:]
    modes = np.asarray(fit["tf_modes"])
    np.testing.assert_allclose(modes @ modes.T, design[:, 1:] @ covariance @ design[:, 1:].T, rtol=1e-10)

    layout, _ = stats.param_layout(bounded)
    base = stats.nominal_params(bounded, 0.)
    zero_index = layout["v"][0]
    truth = stats.predict(bounded, fit, base.at[zero_index].set(0.))[0].at[1].multiply(.95)
    p, value, ok = jax.jit(lambda: stats.minimise(bounded, fit, truth, base, fixed_mu=0.0, max_iter=240))()
    assert bool(ok) and np.isfinite(value)
    assert p[zero_index] == 0. and jax.grad(lambda q: stats.nll(bounded, fit, q, truth))(p)[zero_index] > 0.
    assert np.all((p[slice(*layout["u"])] >= 0) & (p[slice(*layout["u"])] <= 10))
    assert np.all(np.abs(p[slice(*layout["c"])]) <= 20)
    print("Verified datacard TF covariance modes, interior yields and an explicitly certified QCD boundary.")


if __name__ == "__main__":
    main()
