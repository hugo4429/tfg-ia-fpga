"""Genera datos FALSOS con la misma estructura que los reales, para poder
probar toda la cadena antes de tener los datos de la FPGA.

    python scripts/00_generar_datos_sinteticos.py --n 150

Crea datos/raw/<clase>/*.npy (imágenes 64x128 de intensidades). Cada imagen
tiene 1 o 2 patrones de su clase + puntos de ruido, con intensidades de mucho
rango dinámico (por eso la escala log aporta).
CUANDO TENGAS DATOS REALES: bórralos y pon los tuyos en datos/raw/<clase>/.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tfg.utils import resolver  # noqa: E402

H, W = 64, 128


def pintar(img, ys, xs, amp, rng):
    ys, xs = np.clip(ys.astype(int), 0, H - 1), np.clip(xs.astype(int), 0, W - 1)
    img[ys, xs] += amp * rng.lognormal(0, 0.6, len(ys))


def patron(clase, img, rng, x0):
    amp = rng.lognormal(3, 1.0)  # rango dinámico grande entre imágenes
    n = int(rng.integers(40, 90))
    if clase == "linea":
        y0, L = rng.integers(8, H - 8), rng.integers(20, 40)
        xs = x0 + rng.uniform(0, L, n)
        ys = y0 + rng.normal(0, 0.7, n)
    elif clase == "diagonal":
        L = rng.integers(15, 30)
        t = rng.uniform(0, L, n)
        y0 = rng.integers(5, H - L - 5)
        xs, ys = x0 + t + rng.normal(0, 0.7, n), y0 + t * rng.choice([0.8, 1.2])
    elif clase == "arco":
        r = rng.uniform(8, 14)
        t = rng.uniform(0, np.pi, n)
        cy = rng.integers(r + 2, H - 2)
        xs, ys = x0 + r + r * np.cos(t), cy - r * np.sin(t) + rng.normal(0, 0.6, n)
    else:  # bloque: nube compacta, puntos más débiles y densos
        n = n * 2
        cy = rng.integers(10, H - 10)
        xs, ys = x0 + 6 + rng.normal(0, 3, n), cy + rng.normal(0, 3, n)
        amp *= 0.3
    pintar(img, ys, xs, amp, rng)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="imágenes por clase")
    ap.add_argument("--salida", default="datos/raw")
    ap.add_argument("--semilla", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.semilla)
    out = resolver(a.salida)
    for clase in ["arco", "bloque", "diagonal", "linea"]:
        (out / clase).mkdir(parents=True, exist_ok=True)
        for i in range(a.n):
            img = np.zeros((H, W), np.float32)
            n_pat = 1 if rng.random() < 0.6 else 2
            # dos patrones en mitades distintas para que el clustering los pueda separar
            zonas = [rng.integers(5, 40)] if n_pat == 1 else [rng.integers(2, 30), rng.integers(66, 85)]
            for x0 in zonas:
                patron(clase, img, rng, x0)
            ruido = rng.integers(0, 15)  # puntos sueltos
            img[rng.integers(0, H, ruido), rng.integers(0, W, ruido)] += rng.exponential(2, ruido)
            np.save(out / clase / f"{clase}_{i:04d}.npy", img)
    print(f"Generadas {4 * a.n} imágenes en {out}")


if __name__ == "__main__":
    main()
