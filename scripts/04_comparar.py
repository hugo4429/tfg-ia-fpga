"""COMPARA todos los experimentos de un estudio (usa lo que dejó el evaluador).

    python scripts/04_comparar.py runs/rapido [--split test]

Genera en runs/<estudio>/comparacion/:
    resultados.csv          una fila por experimento con todas las métricas
    agregado_semillas.csv   media y desviación entre semillas de la misma config
    ranking.md              tabla ordenada por la puntuación global
    pareto_coste_energia.png, pareto_coste_memoria.png, pareto_coste_latencia.png
    efecto_<param>.png      cómo influye cada parámetro del barrido
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tfg.utils import leer_yaml  # noqa: E402

COLS = ["run", "modelo", "representacion", "accuracy", "f1_macro", "coste_medio", "parametros",
        "macs", "memoria_pesos_kb", "latencia_cpu_ms_mediana", "dsp", "bram_36k", "latencia_fpga_ms",
        "potencia_total_w", "energia_por_inferencia_uj", "cabe_en_fpga", "puntuacion", "valido"]


def pareto(df, x, y="coste_medio"):
    """Modelos no dominados: ningún otro es mejor en x Y en y a la vez."""
    d = df.sort_values([x, y])
    frente, mejor_y = [], float("inf")
    for _, r in d.iterrows():
        if r[y] < mejor_y:
            frente.append(r)
            mejor_y = r[y]
    return pd.DataFrame(frente)


def grafica_pareto(df, x, ruta, logx=True):
    fig, ax = plt.subplots(figsize=(7, 5))
    for m, g in df.groupby("modelo"):
        ax.scatter(g[x], g["coste_medio"], label=m, s=30, alpha=0.8)
    f = pareto(df, x)
    ax.plot(f[x], f["coste_medio"], "k--", lw=1, label="frente de Pareto")
    for _, r in f.iterrows():
        ax.annotate(r["run"][:18], (r[x], r["coste_medio"]), fontsize=6)
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(x)
    ax.set_ylabel("coste medio por error (menor = mejor)")
    ax.legend(fontsize=8)
    ax.set_title(f"Compromiso error vs {x}")
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("estudio")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    est = Path(a.estudio)
    filas = []
    for m in sorted(est.glob(f"*/evaluacion/{a.split}/metricas.json")):
        r = json.loads(m.read_text())
        fila = dict(r["resumen"])
        cambios = r["config_experimento"].get("_cambios", {})
        for k, v in cambios.items():
            fila[f"p:{k}"] = json.dumps(v) if isinstance(v, (list, dict)) else v
        for b, q in r.get("cuantizacion", {}).items():
            fila[f"acc_{b}"] = q["accuracy"]
        fila["coste_bayes"] = r["clasificacion"]["coste_con_decision_bayes"]["coste_medio"]
        filas.append(fila)
    if not filas:
        sys.exit(f"No hay evaluaciones en {est}/*/evaluacion/{a.split}/")
    df = pd.DataFrame(filas)
    out = est / "comparacion"
    out.mkdir(exist_ok=True)
    df.sort_values("puntuacion").to_csv(out / "resultados.csv", index=False)

    # ---- agregado entre semillas
    params = [c for c in df.columns if c.startswith("p:") and c != "p:semilla"]
    metr = ["accuracy", "f1_macro", "coste_medio", "potencia_total_w", "puntuacion"]
    if params and "p:semilla" in df and df["p:semilla"].nunique() > 1:
        ag = df.groupby(params, dropna=False)[metr].agg(["mean", "std"]).sort_values(("puntuacion", "mean"))
        ag.to_csv(out / "agregado_semillas.csv")

    # ---- ranking
    cols = [c for c in COLS if c in df] + [c for c in df if c.startswith("acc_")] + ["coste_bayes"]
    top = df.sort_values(["valido", "puntuacion"], ascending=[False, True])[cols]
    with open(out / "ranking.md", "w", encoding="utf-8") as f:
        f.write(f"# Ranking estudio `{est.name}` ({a.split})\n\n")
        f.write("Ordenado por validez (cumple restricciones) y puntuación global (menor = mejor).\n\n")
        f.write(top.to_markdown(index=False, floatfmt=".4g") if hasattr(top, "to_markdown") else top.to_string())
    try:
        print(top.head(15).to_markdown(index=False, floatfmt=".4g"))
    except ImportError:
        print(top.head(15).to_string(index=False))

    # ---- gráficas
    grafica_pareto(df, "energia_por_inferencia_uj", out / "pareto_coste_energia.png")  # la potencia total la domina la estática
    grafica_pareto(df, "memoria_pesos_kb", out / "pareto_coste_memoria.png")
    grafica_pareto(df, "latencia_fpga_ms", out / "pareto_coste_latencia.png")
    for p in params:
        if df[p].nunique() > 1:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            df.boxplot(column="coste_medio", by=p, ax=ax, rot=30)
            ax.set_title(f"Efecto de {p[2:]} en el coste")
            plt.suptitle("")
            fig.tight_layout()
            fig.savefig(out / f"efecto_{p[2:].replace('.', '_')}.png", dpi=110)
            plt.close(fig)
    print(f"\nResultados en {out}")


if __name__ == "__main__":
    main()
