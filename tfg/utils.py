"""Utilidades comunes: configuración, semillas, rutas."""
import copy
import json
import random
from pathlib import Path

import numpy as np
import yaml

RAIZ = Path(__file__).resolve().parent.parent


def leer_yaml(ruta):
    with open(ruta, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def guardar_yaml(datos, ruta):
    with open(ruta, "w", encoding="utf-8") as f:
        yaml.safe_dump(datos, f, allow_unicode=True, sort_keys=False)


def guardar_json(datos, ruta):
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(datos, f, indent=2, ensure_ascii=False, default=_a_json)


def _a_json(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def poner_clave(cfg, clave_punteada, valor):
    """poner_clave(cfg, 'entrenamiento.lr', 1e-3) -> cfg['entrenamiento']['lr'] = 1e-3"""
    partes = clave_punteada.split(".")
    d = cfg
    for p in partes[:-1]:
        d = d.setdefault(p, {})
    d[partes[-1]] = valor


def obtener_clave(cfg, clave_punteada, defecto=None):
    d = cfg
    for p in clave_punteada.split("."):
        if not isinstance(d, dict) or p not in d:
            return defecto
        d = d[p]
    return d


def fusionar(base, cambios):
    """Copia de 'base' con los cambios (dict de claves punteadas) aplicados."""
    cfg = copy.deepcopy(base)
    for k, v in cambios.items():
        poner_clave(cfg, k, v)
    return cfg


def fijar_semilla(semilla):
    random.seed(semilla)
    np.random.seed(semilla)
    try:
        import torch
        torch.manual_seed(semilla)
        torch.cuda.manual_seed_all(semilla)
    except ImportError:
        pass


def resolver(ruta):
    """Rutas relativas se interpretan respecto a la raíz del proyecto."""
    p = Path(ruta)
    return p if p.is_absolute() else RAIZ / p


def matriz_costes(cfg, clases):
    """Devuelve la matriz de costes (n x n) en el orden de 'clases'.

    Si la config no tiene matriz, coste 1 para cualquier error.
    """
    n = len(clases)
    c = cfg.get("costes") or {}
    if not c.get("matriz"):
        return 1.0 - np.eye(n)
    orden = c.get("clases", clases)
    m = np.asarray(c["matriz"], dtype=float)
    if sorted(orden) != sorted(clases) or m.shape != (n, n):
        raise ValueError(
            f"La matriz de costes ({orden}, {m.shape}) no casa con las clases del dataset {clases}")
    idx = [orden.index(k) for k in clases]
    return m[np.ix_(idx, idx)]
