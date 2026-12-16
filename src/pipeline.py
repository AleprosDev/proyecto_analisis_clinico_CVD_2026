from pathlib import Path
import numpy as np
import pandas as pd

from src.linalg_core import (
    fit_weighted_least_squares,
    residual_orthogonality_norm,
    truncated_svd_analysis,
)
from src.preprocessing import EXPECTED_COLUMNS, load_clinical_dataset, standardize_matrix
from src.risk_index import compute_explainable_risk_index
from src.similarity_engine import find_top_k_similar_patients


def run_cardiovascular_analysis(
    csv_path: str | Path,
    svd_components: int = 4,
    query_patient_index: int = 0,
    top_k_similar: int = 5,
    z_threshold: float = 3.0,
) -> dict:
    """
    Ejecuta el flujo completo de preprocesamiento, álgebra lineal,
    índice de riesgo explicable y similitud entre pacientes.
    """
    df = load_clinical_dataset(csv_path)
    Z, means, stds = standardize_matrix(df)

    # Ejemplo de proyección por mínimos cuadrados: predecir última columna (time)
    # a partir de las 11 variables anteriores en el espacio estandarizado.
    x_ls = fit_weighted_least_squares(Z[:, :-1], Z[:, -1])
    ortho_norm = residual_orthogonality_norm(Z[:, :-1], Z[:, -1], x_ls)

    svd_summary = truncated_svd_analysis(Z, n_components=svd_components)
    risk_df = compute_explainable_risk_index(
        df=df,
        Z=Z,
        columns=EXPECTED_COLUMNS,
        z_threshold=z_threshold,
    )
    similar_df = find_top_k_similar_patients(
        df=df,
        Z=Z,
        query_index=query_patient_index,
        top_k=top_k_similar,
    )

    return {
        "n_patients": len(df),
        "n_features": len(EXPECTED_COLUMNS),
        "means": means,
        "stds": stds,
        "ols_coefficients": x_ls,
        "residual_orthogonality_norm": ortho_norm,
        "svd": svd_summary,
        "risk_table": risk_df,
        "similar_patients": similar_df,
    }


def main() -> None:
    default_csv = Path("data/heart_failure_clinical_records_dataset-selected-columns(1).csv")
    results = run_cardiovascular_analysis(default_csv)

    top_risk = results["risk_table"].sort_values("risk_score", ascending=False).head(5)
    svd = results["svd"]

    print(f"Pacientes analizados: {results['n_patients']} | Variables: {results['n_features']}")
    print(f"Norma de ortogonalidad del residuo (OLS): {results['residual_orthogonality_norm']:.3e}")
    print(
        f"SVD (k={svd['n_components']}) -> energía retenida: {svd['retained_energy']:.4f} | "
        f"error Frobenius rel.: {svd['rel_frobenius_error']:.4f} | "
        f"condición: {svd['condition_number']:.2f}"
    )
    print("\nTop 5 mayor índice de riesgo:")
    print(
        top_risk[
            ["patient_index", "risk_score", "extreme_count", "serum_creatinine", "ejection_fraction", "age"]
        ].to_string(index=False)
    )
    print("\nPacientes similares al paciente 0:")
    print(
        results["similar_patients"][
            ["patient_index", "cosine_similarity", "euclidean_distance", "serum_creatinine", "ejection_fraction", "age"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()