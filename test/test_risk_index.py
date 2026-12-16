import numpy as np

from src.preprocessing import EXPECTED_COLUMNS
from src.risk_index import compute_explainable_risk_index


def test_risk_index_shape_and_contributions(clinical_df, standardized_data):
    Z, _, _ = standardized_data
    risk_df = compute_explainable_risk_index(clinical_df, Z, EXPECTED_COLUMNS)

    assert len(risk_df) == len(clinical_df)
    assert {"patient_index", "risk_score", "extreme_count", "extreme_features"}.issubset(risk_df.columns)
    assert "contrib_serum_creatinine" in risk_df.columns
    assert "contrib_ejection_fraction" in risk_df.columns
    assert np.all(risk_df["extreme_count"] >= 0)


def test_higher_creatinine_lower_ef_increases_risk(clinical_df, standardized_data):
    Z, _, _ = standardized_data
    risk_df = compute_explainable_risk_index(clinical_df, Z, EXPECTED_COLUMNS)

    # Paciente 9 tiene creatinina muy alta (9.4) y puntaje de riesgo alto
    score_p9 = risk_df.loc[risk_df["patient_index"] == 9, "risk_score"].iloc[0]
    median_score = risk_df["risk_score"].median()
    assert score_p9 > median_score