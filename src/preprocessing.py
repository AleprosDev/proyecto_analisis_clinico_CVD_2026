from pathlib import Path
import numpy as np
import pandas as pd

EXPECTED_COLUMNS: list[str] = [
    "age",
    "anaemia",
    "creatinine_phosphokinase",
    "diabetes",
    "ejection_fraction",
    "high_blood_pressure",
    "platelets",
    "serum_creatinine",
    "serum_sodium",
    "sex",
    "smoking",
    "time",
]

def load_clinical_dataset(csv_path: str | Path) -> pd.DataFrame:
    """Carga el CSV clínico y valida que contenga las columnas esperadas sin nulos."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo en: {path}")

    df = pd.read_csv(path)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Faltan columnas requeridas: {missing_cols}")

    df_clean = df[EXPECTED_COLUMNS].copy()
    if df_clean.isna().any().any():
        raise ValueError("El dataset contiene valores faltantes (NaN).")

    return df_clean


def standardize_matrix(
    df: pd.DataFrame, ddof: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Convierte el DataFrame a matriz float64 y estandariza cada columna:
    z_ij = (x_ij - mu_j) / sigma_j.

    Retorna:
        Z: matriz estandarizada de forma (n_pacientes, n_features)
        means: vector de medias por columna (n_features,)
        stds: vector de desvíos estándar por columna (n_features,)
    """
    X = df.to_numpy(dtype=np.float64)
    means = np.mean(X, axis=0)
    stds = np.std(X, axis=0, ddof=ddof)

    # Evita división por cero si alguna columna fuera constante
    safe_stds = np.where(stds == 0.0, 1.0, stds)
    Z = (X - means) / safe_stds
    return Z, means, safe_stds