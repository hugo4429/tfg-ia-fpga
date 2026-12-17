"""MONITOR: tabla con el estado de todos los experimentos de un estudio.

    python scripts/monitor.py runs/rapido              # una vez
    python scripts/monitor.py runs/rapido --vigilar 5  # refresca cada 5 s

Para ver las curvas en vivo:  tensorboard --logdir runs/rapido
"""
import argparse
import json
import os
import time
from pathlib import Path


def fmt_t(seg):
    seg = int(seg)
    return f"{seg // 3600:d}h{seg % 3600 // 60:02d}m" if seg >= 3600 else f"{seg // 60:d}m{seg % 60:02d}s"


def tabla(estudio):
    filas = []
    for d in sorted(Path(estudio).iterdir()):
        e = d / "estado.json"
        if not d.is_dir():
            continue
        if not e.exists():
            filas.append((d.name, "pendiente", "", "", "", "", ""))
            continue
        s = json.loads(e.read_text())
        dur = (s.get("fin") or s.get("actualizado") or time.time()) - s.get("inicio", time.time())
        barra = ""
        if s.get("epocas"):
            p = s.get("epoca", 0) / s["epocas"]
            barra = "█" * int(p * 10) + "·" * (10 - int(p * 10))
        test = ""
        m = d / "evaluacion" / "test" / "metricas.json"
        if m.exists():
            r = json.loads(m.read_text())["resumen"]
            test = f"acc {r['accuracy']:.3f} coste {r['coste_medio']:.3f}"
        mejor = s.get("mejor")
        filas.append((d.name, s["estado"] + (f" ({s.get('error', '')[:40]})" if s["estado"] == "error" else ""),
                      f"{barra} {s.get('epoca', 0)}/{s.get('epocas', '?')}",
                      f"{mejor:.4f}" if isinstance(mejor, (int, float)) else "-",
                      str(s.get("mejor_epoca") or "-"), fmt_t(dur), test))
    cab = ("experimento", "estado", "progreso", "mejor_val", "ep", "tiempo", "test")
    anchos = [max(len(str(f[i])) for f in filas + [cab]) for i in range(len(cab))]
    lineas = ["  ".join(str(c).ljust(w) for c, w in zip(cab, anchos)), "-" * (sum(anchos) + 12)]
    lineas += ["  ".join(str(c).ljust(w) for c, w in zip(f, anchos)) for f in filas]
    cuenta = {}
    for f in filas:
        k = f[1].split(" ")[0]
        cuenta[k] = cuenta.get(k, 0) + 1
    lineas.append("\n" + "  ".join(f"{k}: {v}" for k, v in cuenta.items()))
    return "\n".join(lineas)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("estudio")
    ap.add_argument("--vigilar", type=float, help="segundos entre refrescos")
    a = ap.parse_args()
    while True:
        txt = tabla(a.estudio)
        if a.vigilar:
            os.system("clear")
        print(txt)
        if not a.vigilar:
            break
        time.sleep(a.vigilar)


if __name__ == "__main__":
    main()
