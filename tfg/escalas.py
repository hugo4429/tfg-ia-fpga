"""Escalas lineal y logarítmica de las intensidades.

Las imágenes tienen intensidades con mucho rango dinámico: en escala lineal
solo se ven los puntos fuertes; en escala log también los débiles. Dándole a
la red AMBAS (2 canales) puede aprender la relación entre ellas.
"""
import numpy as np

MODOS = ("lin", "log", "lin+log")


def n_canales(modo):
    return 2 if modo == "lin+log" else 1


def representar(X, modo, max_global=None, normalizacion="global"):
    """X: (N, H, W) intensidades crudas >= 0  ->  (N, C, H, W) float32 en [0, 1]."""
    X = np.clip(np.asarray(X, dtype=np.float32), 0, None)
    if normalizacion == "por_imagen":
        m = X.reshape(len(X), -1).max(axis=1).reshape(-1, 1, 1)
        m = np.where(m > 0, m, 1.0)
    else:
        m = max_global if max_global else float(X.max() or 1.0)

    lin = X / m
    log = np.log1p(X) / np.log1p(m)
    if modo == "lin":
        canales = [lin]
    elif modo == "log":
        canales = [log]
    elif modo == "lin+log":
        canales = [lin, log]
    else:
        raise ValueError(f"Representación desconocida: {modo}. Usa una de {MODOS}")
    return np.stack(canales, axis=1).astype(np.float32)
