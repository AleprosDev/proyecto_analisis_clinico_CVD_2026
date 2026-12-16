import numpy as np
import pandas as pd


def compute_cosine_similarity(
    X: np.ndarray, query_vector: np.ndarray, eps: float = 1e-12
) -> np.ndarray:
    """
    Calcula la similitud del coseno entre cada fila de X (n_pacientes, n_features)
    y un vector de consulta query_vector (n_features,).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    q_arr = np.asarray(query_vector, dtype=np.float64).reshape(-1)

    if X_arr.ndim != 2:
        raise ValueError("X debe ser una matriz bidimensional (2D).")
    if X_arr.shape[1] != q_arr.shape[0]:
        raise ValueError("La dimensión de query_vector debe coincidir con las columnas de X.")

    row_norms = np.linalg.norm(X_arr, axis=1)
    q_norm = float(np.linalg.norm(q_arr))

    if q_norm <= eps:
        return np.zeros(X_arr.shape[0], dtype=np.float64)

    safe_row_norms = np.where(row_norms <= eps, 1.0, row_norms)
    dots = X_arr @ q_arr
    similarities = np.where(row_norms <= eps, 0.0, dots / (safe_row_norms * q_norm))
    return similarities


def find_top_k_similar_patients(
    df: pd.DataFrame,
    Z: np.ndarray,
    query_index: int,
    top_k: int = 5,
    exclude_self: bool = True,
) -> pd.DataFrame:
    """
    Busca los pacientes más similares a `query_index` usando similitud del coseno
    y distancia euclídea en el espacio estandarizado Z.
    """
    n_patients = len(df)
    if not (0 <= query_index < n_patients):
        raise IndexError(f"query_index debe estar entre 0 y {n_patients - 1}.")
    if top_k < 1:
        raise ValueError("top_k debe ser al menos 1.")

    Z_arr = np.asarray(Z, dtype=np.float64)
    query_vec = Z_arr[query_index]

    cos_sim = compute_cosine_similarity(Z_arr, query_vec)
    eucl_dist = np.linalg.norm(Z_arr - query_vec, axis=1)

    order = np.argsort(-cos_sim)
    if exclude_self:
        order = [idx for idx in order if idx != query_index]

    selected_indices = order[:top_k]

    result = df.iloc[selected_indices].copy()
    result.insert(0, "patient_index", selected_indices)
    result.insert(1, "cosine_similarity", np.round(cos_sim[selected_indices], 4))
    result.insert(2, "euclidean_distance", np.round(eucl_dist[selected_indices], 4))
    return result.reset_index(drop=True)