from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from src.linalg_core import truncated_svd_analysis
from src.preprocessing import EXPECTED_COLUMNS, load_clinical_dataset, standardize_matrix
from src.risk_index import compute_explainable_risk_index
from src.similarity_engine import find_top_k_similar_patients


def generate_portfolio_charts(
    csv_path: str | Path = "data/heart_failure_clinical_records_dataset-selected-columns(1).csv",
    output_dir: str | Path = "docs/charts",
    svd_k: int = 4,
    query_patient_index: int = 0,
    top_k_similar: int = 5,
) -> None:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    df = load_clinical_dataset(csv_path)
    Z, _, _ = standardize_matrix(df)

    # 1) Gráfico SVD: cuánta información se conserva al resumir en k componentes
    svd_full = truncated_svd_analysis(Z, n_components=Z.shape[1])
    s = svd_full["all_singular_values"]
    energy_pct = (s**2) / np.sum(s**2) * 100.0
    cum_energy_pct = np.cumsum(energy_pct)
    ks = np.arange(1, len(s) + 1)

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.bar(ks, energy_pct, alpha=0.65, label="Aporte de cada componente (%)")
    ax.plot(ks, cum_energy_pct, marker="o", linewidth=2.2, label="Energía acumulada (%)")
    ax.axvline(
        svd_k,
        linestyle="--",
        linewidth=1.3,
        label=f"k = {svd_k} ({cum_energy_pct[svd_k - 1]:.2f}% acumulado)",
    )
    ax.set_xticks(ks)
    ax.set_xlabel("Cantidad de componentes usadas para resumir (k)")
    ax.set_ylabel("Porcentaje de información retenida (%)")
    ax.set_title("Resumen de datos con SVD: información acumulada según k")
    ax.set_ylim(0, 108)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out_path / "svd_energia_acumulada.png", dpi=150)
    plt.close(fig)

    # 2) Gráfico Índice de Riesgo: top 5 pacientes con mayor puntaje
    risk_df = compute_explainable_risk_index(df, Z, EXPECTED_COLUMNS)
    top5_risk = risk_df.sort_values("risk_score", ascending=False).head(5).iloc[::-1]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels_risk = [
        f"Paciente {int(r.patient_index)} (EF {int(r.ejection_fraction)}%, Cr {r.serum_creatinine:.1f})"
        for _, r in top5_risk.iterrows()
    ]
    ax.barh(labels_risk, top5_risk["risk_score"])
    ax.set_xlabel("Puntaje del índice de riesgo explicable")
    ax.set_title("Top 5 pacientes con mayor puntaje de riesgo en la muestra")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path / "top5_indice_riesgo.png", dpi=150)
    plt.close(fig)

    # 3) Gráfico Similitud: pacientes más parecidos al paciente de consulta
    sim_df = find_top_k_similar_patients(
        df=df, Z=Z, query_index=query_patient_index, top_k=top_k_similar
    ).iloc[::-1]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels_sim = [
        f"Paciente {int(r.patient_index)} (edad {int(r.age)}, EF {int(r.ejection_fraction)}%)"
        for _, r in sim_df.iterrows()
    ]
    ax.barh(labels_sim, sim_df["cosine_similarity"])
    ax.set_xlim(0, 1.0)
    ax.set_xlabel(f"Similitud del coseno respecto al Paciente {query_patient_index}")
    ax.set_title(f"Pacientes con perfil más parecido al Paciente {query_patient_index}")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path / "similitud_paciente_0.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    generate_portfolio_charts()
    print("Gráficos guardados en docs/charts/")