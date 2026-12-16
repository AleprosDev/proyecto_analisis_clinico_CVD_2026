from pathlib import Path
import pytest

from src.preprocessing import load_clinical_dataset, standardize_matrix

CSV_PATH = Path("data/heart_failure_clinical_records_dataset-selected-columns(1).csv")


@pytest.fixture(scope="session")
def clinical_df():
    return load_clinical_dataset(CSV_PATH)


@pytest.fixture(scope="session")
def standardized_data(clinical_df):
    return standardize_matrix(clinical_df)