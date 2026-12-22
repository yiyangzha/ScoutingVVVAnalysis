"""Check the shared-QCD-shape loss and its event-level covariance."""

from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from vvv_diffopt import model, objective, stats


def expected_shape(yields, covariance):
    n_sr, n_band = yields.shape
    by_region, by_band = yields.sum(axis=1), yields.sum(axis=0)
    shared = by_band / by_band.sum()
    left = np.eye(n_sr) - by_region[:, None] / by_band.sum()
    right = np.eye(n_band) - shared[:, None]
    jac = np.kron(left[:-1], right[:-1])
    source = np.zeros((n_sr, n_band, n_sr, n_band))
    for i, block in enumerate(covariance):
        source[:, i, :, i] = block
    propagated = jac @ source.reshape(n_sr * n_band, n_sr * n_band) @ jac.T
    return propagated + 1e-10 * np.diag(np.diag(propagated))


def main():
    yields = np.asarray([[20., 35., 18.], [15., 22., 19.], [4., 8., 13.]])
    mixing = np.eye(3) + np.full((3, 3), .15)
    covariance = np.stack([mixing.T @ np.diag(np.square(yields[:, b]) / 25) @ mixing for b in range(3)])
    frozen_cov = expected_shape(yields, covariance)

    def value(matrix):
        residual = matrix - matrix.sum(axis=1)[:, None] * matrix.sum(axis=0)[None, :] / matrix.sum()
        contrast = residual[:-1, :-1].ravel()
        return contrast @ np.linalg.solve(frozen_cov, contrast) / contrast.size

    actual, ok = objective.shared_qcd_shape(jnp.asarray(yields), jnp.asarray(covariance))
    assert bool(ok)
    np.testing.assert_allclose(actual, value(yields), rtol=1e-11)
    np.testing.assert_allclose(objective.shared_qcd_shape(jnp.asarray(5 * yields), jnp.asarray(25 * covariance))[0], actual)
    common = np.outer([20., 100., 300.], [.2, .5, .3])
    np.testing.assert_allclose(objective.shared_qcd_shape(jnp.asarray(common), jnp.asarray(covariance))[0], 0.0,
                               atol=1e-23)
    grad = jax.grad(lambda y: objective.shared_qcd_shape(y, jnp.asarray(covariance))[0])(jnp.asarray(yields))
    direction = np.arange(9).reshape(3, 3) / 9.0 - 0.25
    eps = 1e-4
    np.testing.assert_allclose(np.sum(np.asarray(grad) * direction),
                               (value(yields + eps * direction) - value(yields - eps * direction)) / (2 * eps),
                               rtol=1e-7, atol=1e-9)

    inputs = np.arange(5, dtype=np.float32)[:, None]
    prep = model.Preprocessor.fit(inputs, np.ones(len(inputs)), ["x"], {}, [])
    net = model.Network(prep, [], 3, 3, [0], jax.random.PRNGKey(0), dtype=jnp.float32)
    net = model.BoxNetwork.from_classifier(net, [[-1., -.4], [.2, .8]], [1, 2], [2, 1], 1.)
    layout = objective.Layout(3, 3, 2, 1, (), (1,), False, 0., qcd_shape_closure=True)
    batch = {"X": jnp.asarray(inputs), "mbin": jnp.asarray([0, 1, 1, 2, 2]),
             "w": jnp.asarray([3., 2., 5., 7., 8.]), "w2": jnp.asarray([1., 1., 1., 1., 1.]),
             "proc": jnp.asarray([stats.QCD, stats.QCD, 1, stats.QCD, stats.QCD]),
             "sample": jnp.asarray([0, 0, 1, 0, 0]), "ratios": jnp.ones((len(inputs), 1))}
    for hard in (False, True):
        enabled = objective.nominal_chunk_stats(net, batch, 1., hard, layout)
        disabled = objective.nominal_chunk_stats(net, batch, 1., hard, replace(layout, qcd_shape_closure=False))
        for name, value in disabled.items():
            np.testing.assert_array_equal(enabled[name], value)
        kept = np.asarray(batch["proc"] == stats.QCD)
        selected = np.asarray(net.partition(batch["X"], 1., hard, 0)[0])[:, 1:]
        weights = selected * np.asarray(batch["w"])[:, None]
        matrix = []
        for b in range(layout.n_bins):
            rows = kept & (np.asarray(batch["mbin"]) == b)
            matrix.append(weights[rows].T @ weights[rows])
        np.testing.assert_allclose(enabled["Cq"], matrix, rtol=1e-7)
    yields = jnp.asarray([[4., 3., 0.], [5., 2., 1.]])
    covariance = jnp.asarray(np.stack([np.diag(var) for var in ([2., 1.], [9., 4.], [0., .25])]))
    support, neff = objective.qcd_support_penalty(yields, covariance, 10.)
    np.testing.assert_allclose(neff, [[8., 1., 0.], [25., 1., 4.]])
    np.testing.assert_allclose(support, np.mean(np.square([.2, .9, 1., 0., .9, .6])))
    np.testing.assert_allclose(objective.qcd_support_penalty(5 * yields, 25 * covariance, 10.)[0], support)
    g = jax.grad(lambda x: objective.qcd_support_penalty(x, covariance, 10.)[0])(yields)
    assert np.isfinite(g).all() and g[0, 0] < 0 and g[0, 2] == g[1, 0] == 0
    print("Verified observed covariance, shared-shape residual, detached covariance gradient and disabled statistics.")


if __name__ == "__main__":
    main()
