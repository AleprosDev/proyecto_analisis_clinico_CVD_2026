import numpy as np
import pytest

from src.similarity_engine import compute_cosine_similarity, find_top_k_similar_patients


def test_cosine_similarity_bounds_and_self():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)
    sims = compute_cosine_similarity(X, X[0])

    assert sims.shape == (3,)
    assert np.isclose(sims[0], 1.0)
    assert np.isclose(sims[1], 0.0)
    assert np.isclose(sims[2], -1.0)


def test_find_top_k_similar_patients_excludes_self(clinical_df, standardized_data):
    Z, _, _ = standardized_data
    top3 = find_top_k_similar_patients(clinical_df, Z, query_index=0, top_k=3, exclude_self=True)

    assert len(top3) == 3
    assert 0 not in top3["patient_index"].values
    assert {"patient_index", "cosine_similarity", "euclidean_distance"}.issubset(top3.columns)


def test_find_top_k_invalid_index_raises(clinical_df, standardized_data):
    Z, _, _ = standardized_data
    with pytest.raises(IndexError):
        find_top_k_similar_patients(clinical_df, Z, query_index=999, top_k=3)