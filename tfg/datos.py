"""Carga de datos crudos y del dataset procesado.

Formato esperado de los datos crudos (datos/raw):

    datos/raw/<nombre_clase>/<fichero>

donde <fichero> puede ser:
  * .png / .jpg / .bmp / .tif  -> imagen (se pasa a escala de grises)
  * .npy con forma (H, W)        -> imagen de intensidades (lo ideal: valores crudos)
  * .npy con forma (N, 2) o (N, 3) -> nube de puntos (x, y[, intensidad]);
                                    se rasteriza a una imagen.

Si tus datos vienen en otro formato (CSV, binario de la FPGA...) solo tienes
que adaptar `leer_fichero`.
"""
from pathlib import Path

import numpy as np
from scipy.ndimage import zoom

EXT_IMAGEN = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def rasterizar(puntos, forma, rango_x=None, rango_y=None, log_x=False, log_y=False):
    """Convierte una nube de puntos (x, y[, intensidad]) en una imagen (H, W).

    log_x / log_y permiten poner los EJES en escala logarítmica.
    """
    puntos = np.asarray(puntos, dtype=float)
    x, y = puntos[:, 0], puntos[:, 1]
    v = puntos[:, 2] if puntos.shape[1] > 2 else np.ones(len(puntos))
    if log_x:
        x = np.log10(np.clip(x, 1e-12, None))
    if log_y:
        y = np.log10(np.clip(y, 1e-12, None))
    H, W = forma
    rx = rango_x or (x.min(), x.max())
    ry = rango_y or (y.min(), y.max())
    img, _, _ = np.histogram2d(y, x, bins=(H, W), range=(ry, rx), weights=v)
    return img[::-1].astype(np.float32)  # eje y hacia arriba


def leer_fichero(ruta, forma, opciones_rasterizado=None):
    ruta = Path(ruta)
    if ruta.suffix.lower() in EXT_IMAGEN:
        import matplotlib.image as mpimg
        img = mpimg.imread(ruta).astype(np.float32)
        if img.ndim == 3:  # RGB(A) -> gris
            img = img[..., :3].mean(axis=2)
    elif ruta.suffix.lower() == ".npy":
        arr = np.load(ruta)
        if arr.ndim == 2 and arr.shape[1] in (2, 3) and arr.shape[0] > 3:
            img = rasterizar(arr, forma, **(opciones_rasterizado or {}))
        else:
            img = arr.astype(np.float32)
    else:
        return None
    if img.shape != tuple(forma):
        img = zoom(img, (forma[0] / img.shape[0], forma[1] / img.shape[1]), order=1)
    return np.clip(img, 0, None).astype(np.float32)


def cargar_raw(carpeta, forma, opciones_rasterizado=None):
    """Devuelve X (N,H,W), y (N,), clases (lista), nombres de fichero."""
    carpeta = Path(carpeta)
    clases = sorted(d.name for d in carpeta.iterdir() if d.is_dir())
    if not clases:
        raise FileNotFoundError(f"No hay subcarpetas de clases en {carpeta}")
    X, y, nombres = [], [], []
    for i, c in enumerate(clases):
        for f in sorted((carpeta / c).iterdir()):
            img = leer_fichero(f, forma, opciones_rasterizado)
            if img is not None:
                X.append(img)
                y.append(i)
                nombres.append(f"{c}/{f.name}")
    return np.stack(X), np.array(y), clases, nombres


def cargar_procesado(ruta):
    """Carga el .npz generado por scripts/02_preparar_dataset.py."""
    d = np.load(ruta, allow_pickle=True)
    return {k: d[k] for k in d.files}


def subconjunto(ds, split):
    m = ds["split"] == split
    return ds["X"][m], ds["y"][m]
