import numpy as np


def fit_weighted_least_squares(
    A: np.ndarray,
    b: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """
    Resuelve el problema de mínimos cuadrados (ordinarios o ponderados):
        min_x || W^{1/2} (A x - b) ||_2

    Args:
        A: Matriz de diseño de forma (n_samples, n_features).
        b: Vector objetivo de forma (n_samples,).
        weights: Pesos no negativos de forma (n_samples,). Si es None, usa pesos 1.

    Returns:
        Vector solución x_hat de forma (n_features,).
    """
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)

    if A_arr.ndim != 2:
        raise ValueError("A debe ser una matriz bidimensional (2D).")
    if A_arr.shape[0] != b_arr.shape[0]:
        raise ValueError("La cantidad de filas de A debe coincidir con la longitud de b.")

    if weights is None:
        x_hat, *_ = np.linalg.lstsq(A_arr, b_arr, rcond=None)
        return x_hat

    w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    if w_arr.shape[0] != b_arr.shape[0]:
        raise ValueError("La longitud de weights debe coincidir con la de b.")
    if np.any(w_arr < 0.0):
        raise ValueError("Todos los pesos deben ser mayores o iguales a 0.")

    sqrt_w = np.sqrt(w_arr)
    A_weighted = A_arr * sqrt_w[:, None]
    b_weighted = b_arr * sqrt_w

    x_hat, *_ = np.linalg.lstsq(A_weighted, b_weighted, rcond=None)
    return x_hat


def residual_orthogonality_norm(A: np.ndarray, b: np.ndarray, x: np.ndarray) -> float:
    """
    Calcula || A^T (b - A x) ||_2.
    En mínimos cuadrados ordinarios (W = I), este valor debe ser cercano a 0.
    """
    A_arr = np.asarray(A, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64).reshape(-1)
    x_arr = np.asarray(x, dtype=np.float64).reshape(-1)

    residual = b_arr - A_arr @ x_arr
    return float(np.linalg.norm(A_arr.T @ residual, ord=2))


def truncated_svd_analysis(X: np.ndarray, n_components: int, eps: float = 1e-12) -> dict:
    """
    Realiza una aproximación de bajo rango de X mediante SVD y devuelve métricas
    de compresión, fidelidad y condicionamiento numérico.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    if X_arr.ndim != 2:
        raise ValueError("X debe ser una matriz bidimensional (2D).")

    max_rank = min(X_arr.shape)
    if not (1 <= n_components <= max_rank):
        raise ValueError(f"n_components debe estar entre 1 y {max_rank}.")

    U, s, Vt = np.linalg.svd(X_arr, full_matrices=False)

    U_k = U[:, :n_components]
    s_k = s[:n_components]
    Vt_k = Vt[:n_components, :]

    X_approx = (U_k * s_k) @ Vt_k

    fro_X = float(np.linalg.norm(X_arr, ord="fro"))
    fro_err = float(np.linalg.norm(X_arr - X_approx, ord="fro"))
    rel_frobenius_error = fro_err / fro_X if fro_X > eps else 0.0

    total_energy = float(np.sum(s**2))
    retained_energy = float(np.sum(s_k**2) / total_energy) if total_energy > eps else 0.0

    n_rows, n_cols = X_arr.shape
    original_entries = n_rows * n_cols
    compressed_entries = n_components * (n_rows + n_cols + 1)
    compression_ratio = original_entries / max(compressed_entries, 1)

    cond_number = float(s[0] / s[-1]) if s[-1] > eps else float("inf")

    return {
        "n_components": n_components,
        "X_approx": X_approx,
        "U_k": U_k,
        "singular_values_k": s_k,
        "Vt_k": Vt_k,
        "all_singular_values": s,
        "retained_energy": retained_energy,
        "rel_frobenius_error": rel_frobenius_error,
        "compression_ratio": float(compression_ratio),
        "condition_number": cond_number,
    }