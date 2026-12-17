"""Entrena UN experimento a partir de su config.

Uso (normalmente lo llama el lanzador, pero se puede usar a mano):
    python -m tfg.entrenamiento --config runs/estudio/0001_xxx/config.yaml

Deja en la carpeta del experimento:
    config.yaml       configuración exacta usada (reproducibilidad)
    estado.json       estado en vivo (lo lee scripts/monitor.py)
    historial.csv     métricas por época (loss, acc, f1, coste, lr, grad_norm, tiempo...)
    tb/               logs de TensorBoard
    modelo.pt | modelo.pkl  mejor modelo según la métrica de selección
"""
import argparse
import csv
import pickle
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from tfg import escalas
from tfg.augmentation import desplazamiento_aleatorio
from tfg.datos import cargar_procesado, subconjunto
from tfg.modelos import MODELOS_SKLEARN, caracteristicas, construir_modelo
from tfg.utils import (fijar_semilla, guardar_json, leer_yaml, matriz_costes,
                       obtener_clave, resolver)


# ---------------------------------------------------------------------------
# Utilidades compartidas con el evaluador
# ---------------------------------------------------------------------------
def preparar_entrada(X, cfg, meta):
    return escalas.representar(
        X, cfg["datos"]["representacion"], max_global=float(meta["max_global"]),
        normalizacion=cfg["datos"].get("normalizacion", "global"))


def cargar_run(carpeta):
    """Carga (modelo, cfg, meta) de un experimento ya entrenado."""
    carpeta = Path(carpeta)
    cfg = leer_yaml(carpeta / "config.yaml")
    if (carpeta / "modelo.pkl").exists():
        with open(carpeta / "modelo.pkl", "rb") as f:
            paquete = pickle.load(f)
        return paquete["modelo"], cfg, paquete["meta"]
    import torch
    paquete = torch.load(carpeta / "modelo.pt", map_location="cpu", weights_only=False)
    meta = paquete["meta"]
    modelo = construir_modelo(cfg["modelo"]["nombre"], meta["in_ch"], len(meta["clases"]),
                              meta["forma"], cfg["modelo"].get("params"))
    modelo.load_state_dict(paquete["state_dict"])
    modelo.eval()
    return modelo, cfg, meta


def predecir_proba(modelo, Xr, batch=256):
    """Probabilidades (N, n_clases) para modelos torch o sklearn."""
    if not hasattr(modelo, "forward"):
        return modelo.predict_proba(caracteristicas(Xr))
    import torch
    modelo.eval()
    disp = next(modelo.parameters()).device
    salidas = []
    with torch.no_grad():
        for i in range(0, len(Xr), batch):
            xb = torch.from_numpy(Xr[i:i + batch]).to(disp)
            salidas.append(torch.softmax(modelo(xb), dim=1).cpu().numpy())
    return np.concatenate(salidas)


# ---------------------------------------------------------------------------
def pesos_de_clase(modo, y, C):
    n = C.shape[0]
    if modo == "balanceado":
        cuenta = np.bincount(y, minlength=n).astype(float)
        w = len(y) / (n * np.maximum(cuenta, 1))
    elif modo == "coste":
        w = C.sum(axis=1) / max(n - 1, 1)  # coste medio de equivocarse con cada clase
        w = np.maximum(w, 1e-3)
    else:
        return None
    return w / w.mean()


class EstadoRun:
    def __init__(self, carpeta, cfg):
        self.ruta = carpeta / "estado.json"
        self.d = {"estado": "entrenando", "epoca": 0,
                  "epocas": cfg["entrenamiento"]["epocas"],
                  "metrica": cfg["entrenamiento"]["metrica_seleccion"],
                  "mejor": None, "mejor_epoca": None, "inicio": time.time()}
        self.guardar()

    def actualizar(self, **kw):
        self.d.update(kw, actualizado=time.time())
        self.guardar()

    def guardar(self):
        guardar_json(self.d, self.ruta)


def mejora(metrica, nuevo, mejor):
    if mejor is None:
        return True
    return nuevo < mejor if "coste" in metrica or "loss" in metrica else nuevo > mejor


def metricas_rapidas(y, proba, C):
    from sklearn.metrics import f1_score
    pred = proba.argmax(1)
    return {"acc": float((pred == y).mean()),
            "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
            "coste_medio": float(C[y, pred].mean())}


# ---------------------------------------------------------------------------
def entrenar_sklearn(cfg, carpeta, ds, meta, C, estado):
    Xtr, ytr = subconjunto(ds, "train")
    Xva, yva = subconjunto(ds, "val")
    params = dict(cfg["modelo"].get("params") or {}, semilla=cfg["semilla"])
    if cfg["entrenamiento"].get("pesos_clase") in ("balanceado", "coste"):
        w = pesos_de_clase(cfg["entrenamiento"]["pesos_clase"], ytr, C)
        params["class_weight"] = {i: float(v) for i, v in enumerate(w)}
    modelo = construir_modelo("rf", meta["in_ch"], len(meta["clases"]), meta["forma"], params)
    t0 = time.time()
    modelo.fit(caracteristicas(preparar_entrada(Xtr, cfg, meta)), ytr)
    m_tr = metricas_rapidas(ytr, predecir_proba(modelo, preparar_entrada(Xtr, cfg, meta)), C)
    m_va = metricas_rapidas(yva, predecir_proba(modelo, preparar_entrada(Xva, cfg, meta)), C)
    fila = {"epoca": 1, **{f"train_{k}": v for k, v in m_tr.items()},
            **{f"val_{k}": v for k, v in m_va.items()}, "tiempo_epoca_s": time.time() - t0}
    escribir_historial(carpeta, [fila])
    with open(carpeta / "modelo.pkl", "wb") as f:
        pickle.dump({"modelo": modelo, "meta": meta}, f)
    met = cfg["entrenamiento"]["metrica_seleccion"]
    estado.actualizar(epoca=1, epocas=1, mejor=fila.get(met), mejor_epoca=1)
    return fila


def escribir_historial(carpeta, filas):
    with open(carpeta / "historial.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0].keys()))
        w.writeheader()
        w.writerows(filas)


def entrenar_torch(cfg, carpeta, ds, meta, C, estado):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.tensorboard import SummaryWriter

    ent = cfg["entrenamiento"]
    disp = ent.get("dispositivo", "auto")
    if disp == "auto":
        disp = "cuda" if torch.cuda.is_available() else "cpu"

    Xtr, ytr = subconjunto(ds, "train")
    Xva, yva = subconjunto(ds, "val")
    Rtr, Rva = preparar_entrada(Xtr, cfg, meta), preparar_entrada(Xva, cfg, meta)

    modelo = construir_modelo(cfg["modelo"]["nombre"], meta["in_ch"], len(meta["clases"]),
                              meta["forma"], cfg["modelo"].get("params")).to(disp)
    n_params = sum(p.numel() for p in modelo.parameters())

    # --- optimizador y scheduler
    opt_nombre, lr, wd = ent["optimizador"], float(ent["lr"]), float(ent.get("weight_decay", 0))
    if opt_nombre == "sgd":
        opt = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    elif opt_nombre == "adam":
        opt = torch.optim.Adam(modelo.parameters(), lr=lr, weight_decay=wd)
    else:
        opt = torch.optim.AdamW(modelo.parameters(), lr=lr, weight_decay=wd)
    sch_nombre = ent.get("scheduler", "ninguno")
    if sch_nombre == "coseno":
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ent["epocas"])
    elif sch_nombre == "step":
        sch = torch.optim.lr_scheduler.StepLR(opt, step_size=max(ent["epocas"] // 3, 1), gamma=0.1)
    elif sch_nombre == "plateau":
        sch = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    else:
        sch = None

    # --- pérdida
    w = pesos_de_clase(ent.get("pesos_clase", "ninguno"), ytr, C)
    w_t = torch.tensor(w, dtype=torch.float32, device=disp) if w is not None else None
    ls = float(ent.get("label_smoothing", 0.0))
    gamma = float(ent.get("gamma_focal", 2.0))

    def perdida(logits, y):
        if ent.get("perdida", "ce") == "focal":
            ce = F.cross_entropy(logits, y, weight=w_t, reduction="none", label_smoothing=ls)
            pt = torch.exp(-F.cross_entropy(logits, y, reduction="none"))
            return ((1 - pt) ** gamma * ce).mean()
        return F.cross_entropy(logits, y, weight=w_t, label_smoothing=ls)

    tb = SummaryWriter(str(carpeta / "tb"))
    rng = np.random.default_rng(cfg["semilla"])
    frac = float(cfg["datos"].get("desplazamiento_online", 0) or 0)
    metrica = ent["metrica_seleccion"]
    mejor, mejor_ep, sin_mejora, historial = None, None, 0, []
    yva_t = torch.from_numpy(yva).to(disp)

    for ep in range(1, ent["epocas"] + 1):
        t0 = time.time()
        modelo.train()
        orden = rng.permutation(len(Rtr))
        loss_sum, aciertos, norma_sum, n_batches = 0.0, 0, 0.0, 0
        for i in range(0, len(orden), ent["batch"]):
            idx = orden[i:i + ent["batch"]]
            xb = Rtr[idx]
            if frac > 0:
                xb = np.stack([desplazamiento_aleatorio(x, rng, frac) for x in xb])
            xb = torch.from_numpy(xb).to(disp)
            yb = torch.from_numpy(ytr[idx]).to(disp)
            opt.zero_grad()
            logits = modelo(xb)
            loss = perdida(logits, yb)
            loss.backward()
            norma = nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=5.0)
            opt.step()
            loss_sum += loss.item() * len(idx)
            aciertos += (logits.argmax(1) == yb).sum().item()
            norma_sum += float(norma)
            n_batches += 1

        modelo.eval()
        with torch.no_grad():
            logits_va = torch.cat([modelo(torch.from_numpy(Rva[j:j + 512]).to(disp))
                                   for j in range(0, len(Rva), 512)])
            val_loss = perdida(logits_va, yva_t).item()
        m_va = metricas_rapidas(yva, torch.softmax(logits_va, 1).cpu().numpy(), C)

        lr_actual = opt.param_groups[0]["lr"]
        fila = {"epoca": ep,
                "train_loss": loss_sum / len(Rtr), "train_acc": aciertos / len(Rtr),
                "val_loss": val_loss, **{f"val_{k}": v for k, v in m_va.items()},
                "lr": lr_actual, "grad_norm": norma_sum / max(n_batches, 1),
                "tiempo_epoca_s": time.time() - t0}
        historial.append(fila)
        for k, v in fila.items():
            if k != "epoca":
                tb.add_scalar(k.replace("_", "/", 1), v, ep)

        if sch is not None:
            sch.step(val_loss) if sch_nombre == "plateau" else sch.step()

        valor = fila[metrica]
        if mejora(metrica, valor, mejor):
            mejor, mejor_ep, sin_mejora = valor, ep, 0
            torch.save({"state_dict": modelo.state_dict(), "meta": meta}, carpeta / "modelo.pt")
        else:
            sin_mejora += 1
        escribir_historial(carpeta, historial)
        estado.actualizar(epoca=ep, mejor=mejor, mejor_epoca=ep if mejor_ep == ep else mejor_ep,
                          val_acc=m_va["acc"], train_loss=fila["train_loss"],
                          n_params=n_params, dispositivo=disp)
        print(f"[ep {ep:3d}] loss {fila['train_loss']:.4f}  val_acc {m_va['acc']:.3f}  "
              f"val_f1 {m_va['f1_macro']:.3f}  val_coste {m_va['coste_medio']:.3f}  lr {lr_actual:.2e}",
              flush=True)
        if sin_mejora >= ent.get("paciencia", 10**9):
            print(f"Early stopping en época {ep} (mejor: {mejor_ep})")
            break

    tb.add_hparams({"modelo": cfg["modelo"]["nombre"], "repr": cfg["datos"]["representacion"],
                    "lr": lr, "batch": ent["batch"], "opt": opt_nombre},
                   {"hparam/mejor": mejor})
    tb.close()
    return historial[mejor_ep - 1]


# ---------------------------------------------------------------------------
def ejecutar(ruta_config):
    ruta_config = Path(ruta_config)
    carpeta = ruta_config.parent
    cfg = leer_yaml(ruta_config)
    estado = EstadoRun(carpeta, cfg)
    try:
        fijar_semilla(cfg["semilla"])
        ds = cargar_procesado(resolver(cfg["datos"]["dataset"]))
        clases = [str(c) for c in ds["clases"]]
        meta = {"clases": clases, "forma": list(ds["X"].shape[1:]),
                "in_ch": escalas.n_canales(cfg["datos"]["representacion"]),
                "max_global": float(ds["max_global"])}
        C = matriz_costes(cfg, clases)
        if cfg["modelo"]["nombre"] in MODELOS_SKLEARN:
            mejor = entrenar_sklearn(cfg, carpeta, ds, meta, C, estado)
        else:
            mejor = entrenar_torch(cfg, carpeta, ds, meta, C, estado)
        estado.actualizar(estado="entrenado", resumen_mejor_epoca=mejor)

        if obtener_clave(cfg, "entrenamiento.evaluar_al_terminar", True):
            estado.actualizar(estado="evaluando")
            r = subprocess.run([sys.executable, "-m", "evaluador", "--run", str(carpeta),
                                "--split", "test", "--rapido"], cwd=str(resolver(".")))
            if r.returncode != 0:
                raise RuntimeError("El evaluador ha fallado (mira log.txt)")
        estado.actualizar(estado="terminado", fin=time.time())
    except Exception as e:
        estado.actualizar(estado="error", error=f"{type(e).__name__}: {e}")
        traceback.print_exc()
        raise


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ejecutar(ap.parse_args().config)
