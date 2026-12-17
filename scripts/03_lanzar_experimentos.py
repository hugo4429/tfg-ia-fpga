"""LANZADOR de experimentos.

Lee un fichero de barrido (configs/barrido_*.yaml), genera todas las
combinaciones y entrena cada una en su propio proceso (si uno falla, los
demás siguen). Cada experimento va a runs/<estudio>/<id>_<descripcion>/.

    python scripts/03_lanzar_experimentos.py configs/barrido_rapido.yaml
    python scripts/03_lanzar_experimentos.py configs/barrido_completo.yaml --paralelo 2
    python scripts/03_lanzar_experimentos.py configs/barrido_completo.yaml --solo-listar

Si se relanza, se SALTA los experimentos ya terminados (útil si se corta).
Para seguir el progreso:  python scripts/monitor.py runs/<estudio> --vigilar
                          tensorboard --logdir runs/<estudio>
"""
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from tfg.utils import RAIZ, fusionar, guardar_yaml, leer_yaml, resolver  # noqa: E402

ABREV = {"modelo.nombre": "", "datos.representacion": "", "entrenamiento.lr": "lr",
         "entrenamiento.batch": "bs", "entrenamiento.optimizador": "", "semilla": "s",
         "entrenamiento.perdida": "", "entrenamiento.pesos_clase": "w"}


def describir(cambios):
    partes = []
    for k, v in cambios.items():
        if isinstance(v, (list, dict)):
            v = hashlib.md5(json.dumps(v).encode()).hexdigest()[:4]
        pref = ABREV.get(k, k.split(".")[-1][:4])
        partes.append(f"{pref}{v}")
    return "_".join(str(p) for p in partes).replace("/", "-").replace(" ", "")[:80]


def generar(barrido):
    """Producto cartesiano de 'barrido' + lista 'extra', todo por cada semilla."""
    combinaciones = []
    rejilla = barrido.get("barrido") or {}
    claves = list(rejilla)
    for valores in itertools.product(*[rejilla[k] for k in claves]):
        combinaciones.append(dict(zip(claves, valores)))
    for extra in barrido.get("extra") or []:
        combinaciones.append(dict(extra))
    # cambios "condicionados": p.ej. params distintos por modelo
    por_modelo = barrido.get("params_por_modelo") or {}
    final = []
    for c in combinaciones or [{}]:
        for p in por_modelo.get(c.get("modelo.nombre"), [None]):
            cc = dict(c)
            if p is not None:
                cc["modelo.params"] = p
            for s in barrido.get("semillas", [0]):
                final.append({**cc, "semilla": s})
    # quitar combinaciones imposibles
    return [c for c in final if not (c.get("modelo.nombre") == "cnn_doble"
                                     and c.get("datos.representacion", "lin+log") != "lin+log")]


def ejecutar_uno(carpeta, hilos=None):
    env = dict(os.environ)
    if hilos:  # repartir los núcleos entre experimentos simultáneos
        env.update(OMP_NUM_THREADS=str(hilos), MKL_NUM_THREADS=str(hilos))
    log = open(carpeta / "log.txt", "w")
    t0 = time.time()
    r = subprocess.run([sys.executable, "-m", "tfg.entrenamiento", "--config", str(carpeta / "config.yaml")],
                       cwd=RAIZ, env=env, stdout=log, stderr=subprocess.STDOUT)
    log.close()
    estado = "OK " if r.returncode == 0 else "ERR"
    print(f"[{estado}] {carpeta.name}  ({time.time() - t0:.0f}s)", flush=True)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("barrido")
    ap.add_argument("--paralelo", type=int, help="experimentos simultáneos")
    ap.add_argument("--solo-listar", action="store_true")
    ap.add_argument("--repetir", action="store_true", help="relanzar también los ya terminados")
    a = ap.parse_args()

    barrido = leer_yaml(resolver(a.barrido))
    base = leer_yaml(resolver(barrido.get("base", "configs/base.yaml")))
    base = fusionar(base, barrido.get("fijo") or {})
    estudio = resolver("runs") / barrido["estudio"]
    estudio.mkdir(parents=True, exist_ok=True)
    guardar_yaml(barrido, estudio / "barrido.yaml")

    combinaciones = generar(barrido)
    print(f"Estudio '{barrido['estudio']}': {len(combinaciones)} experimentos")
    pendientes = []
    for i, cambios in enumerate(combinaciones):
        carpeta = estudio / f"{i:04d}_{describir(cambios)}"
        estado = carpeta / "estado.json"
        if estado.exists() and not a.repetir and json.loads(estado.read_text()).get("estado") == "terminado":
            continue
        print(f"  {carpeta.name}")
        if a.solo_listar:
            continue
        carpeta.mkdir(exist_ok=True)
        cfg = fusionar(base, cambios)
        cfg["_cambios"] = cambios
        guardar_yaml(cfg, carpeta / "config.yaml")
        pendientes.append(carpeta)
    if a.solo_listar or not pendientes:
        print("Nada que lanzar." if not pendientes else "")
        return

    n = a.paralelo or barrido.get("paralelo", 1)
    print(f"\nLanzando {len(pendientes)} (paralelo={n})...\n")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=n) as ex:
        hilos = max(1, (os.cpu_count() or 1) // n)
        codigos = list(ex.map(lambda c: ejecutar_uno(c, hilos), pendientes))
    print(f"\nTerminado en {(time.time() - t0) / 60:.1f} min. Fallos: {sum(c != 0 for c in codigos)}")
    print(f"Compara con:  python scripts/04_comparar.py runs/{barrido['estudio']}")


if __name__ == "__main__":
    main()
