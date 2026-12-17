"""Exploración ANTES de entrenar. Genera en datos/exploracion/:

  segmentacion_ejemplos.png  imágenes originales y los patrones que separa
                             DBSCAN (para ajustar eps/min_samples a ojo)
  kmeans_eleccion_k.png      silueta / inercia / ARI para distintos k
  kmeans_pca.png             imágenes proyectadas en 2D, coloreadas por
                             cluster y por clase
  mosaico_cluster_<k>.png    ejemplos de cada cluster
  resumen.json

    python scripts/01_explorar_clusters.py [--eps 4 --min-samples 4]
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tfg.clustering import explorar_dataset, segmentar_imagen  # noqa: E402
from tfg.datos import cargar_raw  # noqa: E402
from tfg.utils import guardar_json, leer_yaml, resolver  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preparacion.yaml")
    ap.add_argument("--eps", type=float)
    ap.add_argument("--min-samples", type=int)
    ap.add_argument("--n-ejemplos", type=int, default=8)
    a = ap.parse_args()
    cfg = leer_yaml(resolver(a.config))
    cl = cfg["clustering"]
    if a.eps:
        cl["eps"] = a.eps
    if a.min_samples:
        cl["min_samples"] = a.min_samples
    out = resolver("datos/exploracion")
    out.mkdir(parents=True, exist_ok=True)

    X, y, clases, nombres = cargar_raw(resolver(cfg["raw"]), cfg["forma"], cfg.get("rasterizado"))
    print(f"{len(X)} imágenes, clases: {{c: int(n) for c, n in zip(clases, np.bincount(y))}}")

    # ---- 1) segmentación dentro de cada imagen
    rng = np.random.default_rng(0)
    idx = rng.choice(len(X), min(a.n_ejemplos, len(X)), replace=False)
    params = {k: cl[k] for k in ("umbral", "eps", "min_samples", "escala_x", "min_puntos")}
    trozos = [segmentar_imagen(X[i], **params) for i in idx]
    max_t = max(len(t) for t in trozos)
    fig, axs = plt.subplots(len(idx), max_t + 1, figsize=(2.6 * (max_t + 1), 1.5 * len(idx)), squeeze=False)
    for f, (i, ts) in enumerate(zip(idx, trozos)):
        for ax in axs[f]:
            ax.axis("off")
        axs[f, 0].imshow(np.log1p(X[i]), cmap="magma", aspect="auto")
        axs[f, 0].set_title(f"{nombres[i]}", fontsize=7)
        for j, t in enumerate(ts):
            axs[f, j + 1].imshow(np.log1p(t), cmap="viridis", aspect="auto")
            axs[f, j + 1].set_title(f"patrón {j + 1}", fontsize=7)
    fig.suptitle(f"DBSCAN eps={cl['eps']} min_samples={cl['min_samples']}")
    fig.tight_layout()
    fig.savefig(out / "segmentacion_ejemplos.png", dpi=100)
    plt.close(fig)
    n_trozos = [len(segmentar_imagen(img, **params)) for img in X]
    hist = np.bincount(n_trozos)
    print("Patrones por imagen:", {i: int(v) for i, v in enumerate(hist) if v})

    # ---- 2) K-means sobre el dataset
    Z, resultados = explorar_dataset(X, y, ks=range(2, min(10, len(X) - 1)))
    ks = [r["k"] for r, _ in resultados]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.3))
    for ax, clave in zip(axs, ["silueta", "inercia", "ARI_vs_clases"]):
        ax.plot(ks, [r[clave] for r, _ in resultados], "o-")
        ax.set_title(clave)
        ax.set_xlabel("k")
    fig.tight_layout()
    fig.savefig(out / "kmeans_eleccion_k.png", dpi=100)
    plt.close(fig)

    mejor_r, mejor_lab = max(resultados, key=lambda t: t[0]["silueta"])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.5))
    axs[0].scatter(Z[:, 0], Z[:, 1], c=mejor_lab, cmap="tab10", s=8)
    axs[0].set_title(f"K-means k={mejor_r['k']} (mejor silueta)")
    for i, c in enumerate(clases):
        m = y == i
        axs[1].scatter(Z[m, 0], Z[m, 1], s=8, label=c)
    axs[1].set_title("Clases reales")
    axs[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "kmeans_pca.png", dpi=100)
    plt.close(fig)

    for k in np.unique(mejor_lab):
        sel = np.nonzero(mejor_lab == k)[0][:12]
        fig, axs = plt.subplots(3, 4, figsize=(10, 4))
        for ax in axs.flat:
            ax.axis("off")
        for ax, i in zip(axs.flat, sel):
            ax.imshow(np.log1p(X[i]), cmap="magma", aspect="auto")
            ax.set_title(clases[y[i]], fontsize=7)
        fig.suptitle(f"Cluster {k}")
        fig.tight_layout()
        fig.savefig(out / f"mosaico_cluster_{k}.png", dpi=90)
        plt.close(fig)

    guardar_json({"n_imagenes": len(X), "clases": clases, "patrones_por_imagen": hist,
                  "kmeans": [r for r, _ in resultados], "params_dbscan": params},
                 out / "resumen.json")
    print(f"Mejor k por silueta: {mejor_r['k']}  (ARI vs clases = {mejor_r['ARI_vs_clases']:.3f})")
    print(f"Resultados en {out}")


if __name__ == "__main__":
    main()
