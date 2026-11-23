"""Checks of vvv_diffopt.stats on synthetic templates (run with the ml-jax environment:
JAX_PLATFORMS=cpu python tests_diffopt/test_stats.py)."""

import sys
from pathlib import Path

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
        z, mu, ok = jax.jit(lambda i, t, s: stats.spurious_signal(spec, i, i, t, t, s))(inp, truth, sigma)
        assert bool(ok)
        out[sculpt] = (float(z), float(mu))
    print(f"spurious signal: smooth QCD Z={out[0.0][0]:.3f} mu={out[0.0][1]:.3f}; sculpted QCD Z={out[0.3][0]:.3f} "
          f"mu={out[0.3][1]:.3f}")
    assert abs(out[0.0][0]) < 1.0
    assert out[0.3][0] > 2.0


if __name__ == "__main__":
    test_asimov_and_gradient()
    test_spurious_signal()
    print("all passed")
