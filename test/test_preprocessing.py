import numpy as np
import pandas as pd
import pytest

from src.preprocessing import EXPECTED_COLUMNS, load_clinical_dataset, standardize_matrix


def test_load_clinical_dataset_shape_and_columns(clinical_df):
    assert isinstance(clinical_df, pd.DataFrame)
    assert clinical_df.shape == (299, 12)
    assert list(clinical_df.columns) == EXPECTED_COLUMNS
    assert not clinical_df.isna().any().any()


def test_load_clinical_dataset_missing_file_raises(tmp_path):
    missing_file = tmp_path / "no_existe.csv"
    with pytest.raises(FileNotFoundError):
        load_clinical_dataset(missing_file)


def test_load_clinical_dataset_missing_column_raises(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"age": [60.0], "anaemia": [0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="Faltan columnas requeridas"):
        load_clinical_dataset(bad_csv)


def test_standardize_matrix_zero_mean_unit_std(standardized_data):
    Z, means, stds = standardized_data
    assert Z.shape == (299, 12)
    assert means.shape == (12,)
    assert stds.shape == (12,)
    assert np.allclose(np.mean(Z, axis=0), 0.0, atol=1e-12)
    assert np.allclose(np.std(Z, axis=0, ddof=1), 1.0, atol=1e-12)