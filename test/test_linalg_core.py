import numpy as np
import pytest

from src.linalg_core import (
    fit_weighted_least_squares,
    residual_orthogonality_norm,
    truncated_svd_analysis,
)


def test_ols_residual_orthogonality(standardized_data):
    Z, _, _ = standardized_data
    A = Z[:, :-1]
    b = Z[:, -1]

    x_hat = fit_weighted_least_squares(A, b)
    ortho = residual_orthogonality_norm(A, b, x_hat)
    assert x_hat.shape == (A.shape[1],)
    assert ortho < 1e-11


def test_wls_matches_ols_with_unit_weights(standardized_data):
    Z, _, _ = standardized_data
    A = Z[:, :-1]
    b = Z[:, -1]
    unit_weights = np.ones(len(b), dtype=np.float64)

    x_ols = fit_weighted_least_squares(A, b, weights=None)
    x_wls = fit_weighted_least_squares(A, b, weights=unit_weights)
    assert np.allclose(x_ols, x_wls, atol=1e-12)


def test_wls_negative_weight_raises():
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    b = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="mayores o iguales a 0"):
        fit_weighted_least_squares(A, b, weights=np.array([1.0, -0.5]))


def test_truncated_svd_monotone_energy(standardized_data):
    Z, _, _ = standardized_data
    svd_k2 = truncated_svd_analysis(Z, n_components=2)
    svd_k6 = truncated_svd_analysis(Z, n_components=6)

    assert 0.0 < svd_k2["retained_energy"] < svd_k6["retained_energy"] <= 1.0
    assert svd_k6["rel_frobenius_error"] < svd_k2["rel_frobenius_error"]
    assert svd_k2["condition_number"] > 0.0