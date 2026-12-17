"""Gráficas del evaluador (PNG)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


def confusion(cm, clases, ruta, titulo, normalizar=False):
    m = cm.astype(float)
    if normalizar:
        m = m / np.maximum(m.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 * len(clases) + 2, 1.1 * len(clases) + 1.5))
    im = ax.imshow(m, cmap="Blues")
    ax.set_xticks(range(len(clases)), clases, rotation=45, ha="right")
    ax.set_yticks(range(len(clases)), clases)
    ax.set_xlabel("Predicho")
    ax.set_ylabel("Real")
    for i in range(len(clases)):
        for j in range(len(clases)):
            txt = f"{m[i, j]:.2f}" if normalizar else f"{m[i, j]:g}"
            ax.text(j, i, txt, ha="center", va="center",
                    color="white" if m[i, j] > m.max() / 2 else "black", fontsize=9)
    ax.set_title(titulo)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def roc(y, proba, clases, ruta):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    for i, c in enumerate(clases):
        if (y == i).any() and (y != i).any():
            fpr, tpr, _ = roc_curve(y == i, proba[:, i])
            ax.plot(fpr, tpr, label=c)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("Falsos positivos")
    ax.set_ylabel("Verdaderos positivos")
    ax.set_title("Curvas ROC (una clase contra el resto)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def calibracion(y, proba, ruta, n_bins=10):
    conf, acierto = proba.max(1), proba.argmax(1) == y
    bordes = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    for a, b in zip(bordes[:-1], bordes[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            xs.append(conf[m].mean())
            ys.append(acierto[m].mean())
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, label="perfecta")
    ax.plot(xs, ys, "o-", label="modelo")
    ax.set_xlabel("Confianza del modelo")
    ax.set_ylabel("Acierto real")
    ax.set_title("Calibración")
    ax.legend()
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def curvas_entrenamiento(ruta_csv, ruta):
    h = pd.read_csv(ruta_csv)
    if len(h) < 2:
        return
    pares = [("Loss", ["train_loss", "val_loss"]), ("Accuracy", ["train_acc", "val_acc"]),
             ("Coste medio (val)", ["val_coste_medio"]), ("Learning rate", ["lr"])]
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.4))
    for ax, (t, cols) in zip(axs, pares):
        for c in cols:
            if c in h:
                ax.plot(h["epoca"], h[c], label=c)
        ax.set_title(t)
        ax.set_xlabel("época")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def capas(capas_info, ruta):
    con_pesos = [c for c in capas_info if c["pesos"]]
    if not con_pesos:
        return
    nombres = [c["capa"] for c in con_pesos]
    fig, axs = plt.subplots(1, 2, figsize=(12, 0.35 * len(nombres) + 1.8))
    axs[0].barh(nombres, [c["macs"] for c in con_pesos])
    axs[0].set_title("MACs por capa (≈ trabajo / energía)")
    axs[1].barh(nombres, [c["pesos"] for c in con_pesos], color="tab:orange")
    axs[1].set_title("Pesos por capa (≈ memoria / DSPs)")
    for a in axs:
        a.invert_yaxis()
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)


def errores_ejemplo(X, y, pred, clases, C, ruta, n=12):
    """Muestra los errores MÁS CAROS para poder mirarlos a ojo."""
    errores = np.nonzero(y != pred)[0]
    if len(errores) == 0:
        return
    orden = errores[np.argsort(-C[y[errores], pred[errores]])][:n]
    cols = min(4, len(orden))
    filas = int(np.ceil(len(orden) / cols))
    fig, axs = plt.subplots(filas, cols, figsize=(3.2 * cols, 2.2 * filas), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, i in zip(axs.flat, orden):
        ax.imshow(np.log1p(X[i]), cmap="magma", aspect="auto")
        ax.set_title(f"real {clases[y[i]]} → {clases[pred[i]]}\ncoste {C[y[i], pred[i]]:g}", fontsize=8)
    fig.suptitle("Errores más costosos (escala log)")
    fig.tight_layout()
    fig.savefig(ruta, dpi=110)
    plt.close(fig)
