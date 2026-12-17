"""Construye el dataset de entrenamiento:

  raw  ->  split (train/val/test por imagen original)
       ->  clustering (separa patrones; en los 3 splits, como haría la FPGA)
       ->  data augmentation (desplazamiento horizontal; SOLO train)
       ->  datos/procesado/dataset.npz

    python scripts/02_preparar_dataset.py [--config configs/preparacion.yaml]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tfg.augmentation import aumentar  # noqa: E402
from tfg.clustering import segmentar_imagen  # noqa: E402
from tfg.datos import cargar_raw  # noqa: E402
from tfg.utils import guardar_json, guardar_yaml, leer_yaml, resolver  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/preparacion.yaml")
    a = ap.parse_args()
    cfg = leer_yaml(resolver(a.config))
    sem = cfg["semilla"]

    X, y, clases, nombres = cargar_raw(resolver(cfg["raw"]), cfg["forma"], cfg.get("rasterizado"))
    ids = np.arange(len(X))

    # ---- split por imagen original, estratificado por clase
    pv, pt = cfg["split"]["val"], cfg["split"]["test"]
    id_tr, id_tmp = train_test_split(ids, test_size=pv + pt, stratify=y, random_state=sem)
    id_va, id_te = train_test_split(id_tmp, test_size=pt / (pv + pt), stratify=y[id_tmp], random_state=sem)
    split_de = {}
    for s, lista in (("train", id_tr), ("val", id_va), ("test", id_te)):
        for i in lista:
            split_de[i] = s

    # ---- clustering
    cl = cfg["clustering"]
    Xs, ys, gs, ss, aug = [], [], [], [], []
    for i in ids:
        if cl["activar"]:
            trozos = segmentar_imagen(X[i], cl["umbral"], cl["eps"], cl["min_samples"],
                                      cl["escala_x"], cl["min_puntos"])
            if cl.get("mantener_original") and len(trozos) > 1:
                trozos = [X[i]] + trozos
        else:
            trozos = [X[i]]
        for t in trozos:
            Xs.append(t), ys.append(y[i]), gs.append(i), ss.append(split_de[i]), aug.append(False)
    Xs, ys, gs, ss, aug = map(np.array, (Xs, ys, gs, ss, aug))

    # ---- augmentation (solo train)
    au = cfg["augmentation"]
    if au["activar"] and au["n_copias"] > 0:
        m = ss == "train"
        Xa, ya, ga = aumentar(Xs[m], ys[m], gs[m], au["n_copias"], au["max_frac"], sem)
        Xs = np.concatenate([Xs, Xa])
        ys = np.concatenate([ys, ya])
        gs = np.concatenate([gs, ga])
        ss = np.concatenate([ss, np.array(["train"] * len(ya))])
        aug = np.concatenate([aug, np.ones(len(ya), bool)])

    max_global = float(Xs[ss == "train"].max())
    salida = resolver(cfg["salida"])
    salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(salida, X=Xs.astype(np.float32), y=ys, grupo=gs, split=ss, aumentada=aug,
                        clases=np.array(clases), max_global=max_global,
                        nombres_originales=np.array(nombres))

    resumen = {"clases": clases, "imagenes_originales": len(X), "muestras_finales": len(Xs),
               "max_global_train": max_global}
    for s in ("train", "val", "test"):
        m = ss == s
        resumen[s] = {"total": int(m.sum()), "aumentadas": int((m & aug).sum()),
                      "por_clase": {c: int(((ys == i) & m).sum()) for i, c in enumerate(clases)}}
    guardar_json(resumen, salida.with_suffix(".resumen.json"))
    guardar_yaml(cfg, salida.with_suffix(".preparacion.yaml"))
    for s in ("train", "val", "test"):
        print(f"{s:5s}: {resumen[s]}")
    print(f"Guardado en {salida}")


if __name__ == "__main__":
    main()
