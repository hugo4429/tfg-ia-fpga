"""EVALUADOR: programa independiente que analiza un modelo ya entrenado.

Ejemplos:
    # Evaluar un experimento sobre el conjunto de test
    python -m evaluador --run runs/estudio1/0003_cnn_lin+log

    # Varios a la vez, probando cuantización a 8, 6 y 4 bits
    python -m evaluador --run runs/estudio1/* --bits 8 6 4

    # Con los informes REALES de Vivado (sustituyen a la estimación)
    python -m evaluador --run runs/estudio1/0003 --vivado-power power.rpt --vivado-util util.rpt

Resultado en <run>/evaluacion/<split>/:
    metricas.json  todo lo calculado (lo usa scripts/04_comparar.py)
    informe.md     resumen legible
    *.png          matrices de confusión, curvas ROC, calibración, capas...
"""
import argparse
import glob
import sys
from pathlib import Path

import numpy as np

from evaluador import graficas, hardware
from evaluador.informe import escribir_informe
from evaluador.metricas import evaluar_clasificacion
from tfg.datos import cargar_procesado, subconjunto
from tfg.entrenamiento import cargar_run, predecir_proba, preparar_entrada
from tfg.modelos import caracteristicas
from tfg.utils import guardar_json, leer_yaml, matriz_costes, resolver


def puntuar(plano, cfg_hw):
    p = cfg_hw.get("puntuacion", {})
    total = sum(peso * float(plano.get(k, 0) or 0) for k, peso in p.get("pesos", {}).items())
    r = cfg_hw.get("restricciones") or p.get("restricciones", {})
    incumple = []
    if "latencia_fpga_ms_max" in r and plano["latencia_fpga_ms"] > r["latencia_fpga_ms_max"]:
        incumple.append("latencia")
    if "potencia_total_w_max" in r and plano["potencia_total_w"] > r["potencia_total_w_max"]:
        incumple.append("potencia")
    if "accuracy_min" in r and plano["accuracy"] < r["accuracy_min"]:
        incumple.append("accuracy")
    if r.get("cabe_en_fpga") and not plano.get("cabe_en_fpga", True):
        incumple.append("no_cabe")
    return {"puntuacion": total, "valido": not incumple, "incumple": incumple}


def evaluar_run(carpeta, args, cfg_hw):
    carpeta = Path(carpeta)
    modelo, cfg, meta = cargar_run(carpeta)
    clases = list(meta["clases"])
    C = matriz_costes(cfg, clases)
    criticos = (cfg.get("costes") or {}).get("errores_criticos", [])
    ds = cargar_procesado(resolver(args.datos or cfg["datos"]["dataset"]))
    X, y = subconjunto(ds, args.split)
    if len(y) == 0:
        raise ValueError(f"El split '{args.split}' está vacío")
    Xr = preparar_entrada(X, cfg, meta)
    es_torch = hasattr(modelo, "forward")
    salida = carpeta / "evaluacion" / args.split
    salida.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------ métricas de clasificación
    proba = predecir_proba(modelo, Xr)
    res, cm, cm_bayes, pred = evaluar_clasificacion(
        y, proba, clases, C, criticos, n_bootstrap=0 if args.rapido else args.bootstrap)

    # ------------------------------------------------ hardware
    bw, ba = cfg_hw["bits_pesos"], cfg_hw["bits_activaciones"]
    if es_torch:
        import torch
        torch.set_num_threads(1)
        resumen = hardware.resumen_modelo_torch(modelo, Xr.shape[1:], bw, ba)
        x1 = torch.from_numpy(Xr[:1])
        with torch.no_grad():
            lat = hardware.latencia_cpu(modelo, x1, 30 if args.rapido else 200)
    else:
        n_feat = caracteristicas(Xr[:1]).shape[1]
        resumen = hardware.resumen_modelo_sklearn(modelo, n_feat)
        lat = hardware.latencia_cpu(lambda x: modelo.predict_proba(caracteristicas(x)), Xr[:1],
                                    10 if args.rapido else 50, 3)
    fpga = hardware.estimar_fpga(resumen, cfg_hw, es_arbol=not es_torch)
    if args.vivado_power:
        fpga.update(hardware.leer_vivado_power(args.vivado_power))
    if args.vivado_util:
        fpga.update(hardware.leer_vivado_util(args.vivado_util))

    # ------------------------------------------------ cuantización
    cuant = {}
    if es_torch and args.bits:
        for b in args.bits:
            pq = predecir_proba(hardware.cuantizar_pesos(modelo, b), Xr)
            pb = pq.argmax(1)
            cuant[f"{b}bits"] = {"accuracy": float((pb == y).mean()),
                                 "coste_medio": float(C[y, pb].mean()),
                                 "caida_accuracy": float(res["accuracy"] - (pb == y).mean())}

    # ------------------------------------------------ juntar y puntuar
    plano = {
        "run": carpeta.name, "modelo": cfg["modelo"]["nombre"],
        "representacion": cfg["datos"]["representacion"],
        "accuracy": res["accuracy"], "f1_macro": res["f1_macro"],
        "coste_medio": res["coste"]["coste_medio"],
        **{k: v for k, v in resumen.items() if k != "capas"}, **lat,
        **{k: v for k, v in fpga.items()},
    }
    plano.update(puntuar(plano, cfg_hw))

    resultado = {"run": str(carpeta), "split": args.split, "n_muestras": int(len(y)),
                 "clases": clases, "matriz_costes": C, "resumen": plano,
                 "clasificacion": res, "matriz_confusion": cm,
                 "matriz_confusion_decision_bayes": cm_bayes,
                 "hardware": {"modelo": resumen, "latencia_cpu": lat, "fpga": fpga,
                              "config_fpga": cfg_hw},
                 "cuantizacion": cuant, "config_experimento": cfg}
    guardar_json(resultado, salida / "metricas.json")

    # ------------------------------------------------ gráficas e informe
    graficas.confusion(cm, clases, salida / "confusion.png", "Matriz de confusión")
    graficas.confusion(cm, clases, salida / "confusion_normalizada.png", "Confusión normalizada (recall)", normalizar=True)
    graficas.confusion(cm * C, clases, salida / "confusion_coste.png", "Coste acumulado por tipo de error")
    graficas.roc(y, proba, clases, salida / "roc.png")
    graficas.calibracion(y, proba, salida / "calibracion.png")
    if (carpeta / "historial.csv").exists():
        graficas.curvas_entrenamiento(carpeta / "historial.csv", salida / "curvas_entrenamiento.png")
    if resumen["capas"]:
        graficas.capas(resumen["capas"], salida / "macs_por_capa.png")
    graficas.errores_ejemplo(X, y, pred, clases, C, salida / "peores_errores.png")
    escribir_informe(resultado, salida / "informe.md")
    return plano


def main(argv=None):
    ap = argparse.ArgumentParser(description="Evaluador de modelos del TFG")
    ap.add_argument("--run", nargs="+", required=True, help="carpeta(s) de experimento (admite comodines)")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--datos", help="otro dataset .npz (por defecto el de la config del run)")
    ap.add_argument("--fpga", default="configs/fpga.yaml")
    ap.add_argument("--bits", nargs="*", type=int, default=[8, 6, 4])
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--vivado-power")
    ap.add_argument("--vivado-util")
    ap.add_argument("--rapido", action="store_true", help="sin bootstrap y menos repeticiones de latencia")
    args = ap.parse_args(argv)

    cfg_hw = leer_yaml(resolver(args.fpga))
    runs = [p for patron in args.run for p in (glob.glob(patron) or [patron])]
    errores = 0
    for r in runs:
        if not (Path(r) / "config.yaml").exists():
            continue
        try:
            p = evaluar_run(r, args, cfg_hw)
            print(f"{p['run']:40s} acc={p['accuracy']:.3f} coste={p['coste_medio']:.3f} "
                  f"params={p['parametros']} P={p['potencia_total_w']:.3f}W "
                  f"lat_fpga={p['latencia_fpga_ms'] * 1000:.1f}us valido={p['valido']}")
        except Exception as e:  # noqa: BLE001
            errores += 1
            print(f"ERROR evaluando {r}: {e}", file=sys.stderr)
            if len(runs) == 1:
                raise
    return 1 if errores else 0


if __name__ == "__main__":
    sys.exit(main())
