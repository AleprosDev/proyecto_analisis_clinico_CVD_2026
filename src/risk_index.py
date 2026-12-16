import numpy as np
import pandas as pd

DEFAULT_RISK_WEIGHTS: dict[str, float] = {
    "serum_creatinine": 0.35,      # valores altos aumentan el riesgo
    "ejection_fraction": -0.35,    # valores bajos aumentan el riesgo
    "age": 0.15,                   # mayor edad aumenta el riesgo
    "serum_sodium": -0.10,         # sodio sérico bajo aumenta el riesgo
    "high_blood_pressure": 0.05,   # hipertensión suma un peso leve
}


def compute_explainable_risk_index(
    df: pd.DataFrame,
    Z: np.ndarray,
    columns: list[str],
    weights: dict[str, float] | None = None,
    z_threshold: float = 3.0,
) -> pd.DataFrame:
    """
    Calcula un índice de riesgo explicable a partir de la matriz estandarizada Z,
    el aporte de cada variable ponderada y la cantidad de valores extremos (|z| > z_threshold).
    """
    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim != 2 or Z_arr.shape[0] != len(df) or Z_arr.shape[1] != len(columns):
        raise ValueError("Las dimensiones de Z no coinciden con df y columns.")
    if z_threshold <= 0:
        raise ValueError("z_threshold debe ser mayor que 0.")

    active_weights = DEFAULT_RISK_WEIGHTS if weights is None else weights
    col_to_idx = {col: idx for idx, col in enumerate(columns)}

    unknown_cols = [c for c in active_weights if c not in col_to_idx]
    if unknown_cols:
        raise ValueError(f"Columnas en weights no presentes en columns: {unknown_cols}")

    risk_score = np.zeros(len(df), dtype=np.float64)
    contrib_data: dict[str, np.ndarray] = {}

    for col, w in active_weights.items():
        z_col = Z_arr[:, col_to_idx[col]]
        contrib = float(w) * z_col
        contrib_data[f"contrib_{col}"] = contrib
        risk_score += contrib

    extreme_mask = np.abs(Z_arr) > float(z_threshold)
    extreme_counts = np.sum(extreme_mask, axis=1)

    extreme_labels: list[str] = []
    for row_idx in range(len(df)):
        flagged = [
            f"{columns[c_idx]}(z={Z_arr[row_idx, c_idx]:+.2f})"
            for c_idx in np.where(extreme_mask[row_idx])[0]
        ]
        extreme_labels.append(", ".join(flagged) if flagged else "ninguno")

    out = pd.DataFrame(
        {
            "patient_index": np.arange(len(df), dtype=int),
            "risk_score": np.round(risk_score, 4),
            "extreme_count": extreme_counts.astype(int),
            "extreme_features": extreme_labels,
        }
    )

    for col_name, values in contrib_data.items():
        out[col_name] = np.round(values, 4)

    for col in active_weights:
        if col in df.columns:
            out[col] = df[col].values

    return out