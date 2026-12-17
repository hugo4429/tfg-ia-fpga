"""Data augmentation por desplazamiento horizontal.

Se desplaza el patrón a izquierda/derecha SIN que se salga de la imagen
(se calcula cuánto margen tiene a cada lado). Lo que queda vacío se rellena
con ceros.

IMPORTANTE: esto solo es válido si la posición horizontal NO define la clase.
Si el eje X es, por ejemplo, una frecuencia y la clase depende de dónde está
el patrón, desplazar cambiaría la clase -> limita `max_frac` o no lo uses.
"""
import numpy as np


def desplazar_h(img, dx):
    """Desplaza dx columnas (positivo = derecha) rellenando con ceros."""
    out = np.zeros_like(img)
    if dx > 0:
        out[..., dx:] = img[..., :-dx]
    elif dx < 0:
        out[..., :dx] = img[..., -dx:]
    else:
        out[...] = img
    return out


def margen_h(img):
    """(margen_izquierdo, margen_derecho) en columnas vacías."""
    cols = np.nonzero(img.reshape(-1, img.shape[-1]).sum(axis=0) > 0)[0]
    if len(cols) == 0:
        return 0, 0
    return int(cols[0]), int(img.shape[-1] - 1 - cols[-1])


def desplazamiento_aleatorio(img, rng, max_frac=0.25):
    izq, der = margen_h(img)
    lim = int(max_frac * img.shape[-1])
    lo, hi = -min(izq, lim), min(der, lim)
    if hi <= lo:
        return img
    dx = int(rng.integers(lo, hi + 1))
    return desplazar_h(img, dx)


def aumentar(X, y, grupos, n_copias=4, max_frac=0.25, semilla=0):
    """Genera n_copias desplazadas de cada imagen. Devuelve solo las NUEVAS."""
    rng = np.random.default_rng(semilla)
    Xa, ya, ga = [], [], []
    for img, et, g in zip(X, y, grupos):
        for _ in range(n_copias):
            Xa.append(desplazamiento_aleatorio(img, rng, max_frac))
            ya.append(et)
            ga.append(g)
    if not Xa:
        return X[:0], y[:0], grupos[:0]
    return np.stack(Xa), np.array(ya), np.array(ga)
