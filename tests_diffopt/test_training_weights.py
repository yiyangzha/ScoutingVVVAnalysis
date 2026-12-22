"""Check physical sample composition and class balance in supervised training."""

import numpy as np

from vvv_diffopt.train import physical_sample_class_weights


def main():
    weight = np.array([9., -3., 2., 1., 14., -2., 5., 1.])
    sample = np.repeat(np.arange(4), 2)
    labels = np.repeat(np.arange(2), 4)
    arrays = {"w": weight, "sample": sample, "cls": labels}
    names = ["qcd_lower", "qcd_high", "top_a", "top_b"]
    plain = physical_sample_class_weights(arrays, 1., np.ones(4), names)
    boost = physical_sample_class_weights(arrays, 1., np.array([1., 3., 1., 1.]), names)
    np.testing.assert_allclose(np.bincount(labels, weights=plain), [4., 4.])
    np.testing.assert_allclose(np.bincount(labels, weights=boost), [4., 4.])
    np.testing.assert_allclose(np.bincount(sample, weights=plain), [8 / 3, 4 / 3, 8 / 3, 4 / 3])
    np.testing.assert_allclose(np.bincount(sample, weights=boost), [1.6, 2.4, 8 / 3, 4 / 3])
    assert np.all(boost > 0)
    np.testing.assert_array_equal(arrays["w"], [9., -3., 2., 1., 14., -2., 5., 1.])
    print("Verified equal class totals, physical signed-yield sample shares and QCD-only relative scaling.")


if __name__ == "__main__":
    main()
