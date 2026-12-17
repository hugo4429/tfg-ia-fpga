"""Métricas de hardware: parámetros, operaciones, memoria, latencia y una
estimación de recursos y potencia en FPGA. También lee informes reales de
Vivado si se le pasan.
"""
import copy
import math
import re
import time

import numpy as np

BRAM_BITS = 36 * 1024


# ---------------------------------------------------------------------------
# Perfil por capas (modelos PyTorch)
# ---------------------------------------------------------------------------
def perfil_torch(modelo, forma_entrada):
    """Recorre el modelo con una entrada falsa y apunta, capa a capa:
    pesos, MACs (multiplicación-acumulación) y tamaño de la salida."""
    import torch
    import torch.nn as nn

    capas, hooks = [], []

    def hook(nombre):
        def f(mod, entrada, salida):
            info = {"capa": nombre, "tipo": type(mod).__name__,
                    "salida": int(salida.numel()), "entrada": int(entrada[0].numel()),
                    "pesos": 0, "macs": 0, "posiciones": 1}
            if isinstance(mod, nn.Conv2d):
                info["pesos"] = int(mod.weight.numel())
                pos = salida.shape[2] * salida.shape[3]
                info["posiciones"] = int(pos)
                info["macs"] = int(salida.numel() * mod.in_channels // mod.groups
                                   * mod.kernel_size[0] * mod.kernel_size[1])
            elif isinstance(mod, nn.Linear):
                info["pesos"] = int(mod.weight.numel())
                info["macs"] = int(mod.in_features * mod.out_features)
            capas.append(info)
        return f

    for nombre, mod in modelo.named_modules():
        if len(list(mod.children())) == 0:
            hooks.append(mod.register_forward_hook(hook(nombre)))
    modelo.eval()
    with torch.no_grad():
        modelo(torch.zeros(1, *forma_entrada))
    for h in hooks:
        h.remove()
    return capas


def resumen_modelo_torch(modelo, forma_entrada, bits_pesos=8, bits_act=8):
    capas = perfil_torch(modelo, forma_entrada)
    n_params = sum(p.numel() for p in modelo.parameters())
    macs = sum(c["macs"] for c in capas)
    pico_act = max(c["entrada"] + c["salida"] for c in capas)
    return {
        "parametros": int(n_params),
        "macs": int(macs),
        "flops": int(2 * macs),
        "memoria_pesos_kb_fp32": n_params * 4 / 1024,
        "memoria_pesos_kb": n_params * bits_pesos / 8 / 1024,
        "memoria_activaciones_pico_kb": pico_act * bits_act / 8 / 1024,
        "capas": capas,
    }


def resumen_modelo_sklearn(modelo, n_features):
    nodos = sum(e.tree_.node_count for e in modelo.estimators_)
    prof = max(e.tree_.max_depth for e in modelo.estimators_)
    bits_nodo = 16 + 8 + 2 * 16  # umbral + índice de característica + 2 hijos
    return {"parametros": int(nodos), "macs": 0, "flops": 0, "nodos": int(nodos),
            "profundidad_max": int(prof), "n_arboles": len(modelo.estimators_),
            "n_caracteristicas": int(n_features),
            "memoria_pesos_kb_fp32": nodos * bits_nodo / 8 / 1024,
            "memoria_pesos_kb": nodos * bits_nodo / 8 / 1024,
            "memoria_activaciones_pico_kb": n_features * 2 / 1024, "capas": []}


# ---------------------------------------------------------------------------
# Latencia en CPU (referencia; NO es la latencia en FPGA)
# ---------------------------------------------------------------------------
def latencia_cpu(fn, entrada, repeticiones=200, calentamiento=20):
    for _ in range(calentamiento):
        fn(entrada)
    tiempos = []
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        fn(entrada)
        tiempos.append((time.perf_counter() - t0) * 1000)
    t = np.array(tiempos)
    return {"latencia_cpu_ms_mediana": float(np.median(t)),
            "latencia_cpu_ms_p95": float(np.quantile(t, 0.95)),
            "inferencias_por_s_cpu": float(1000 / np.median(t))}


# ---------------------------------------------------------------------------
# Estimación FPGA (modelo analítico sencillo, estilo hls4ml)
# ---------------------------------------------------------------------------
def estimar_fpga(resumen, hw, es_arbol=False):
    """Estimación de primer orden. Supuestos:
      - Cada capa tiene ceil(pesos/reuse) multiplicadores (≈ DSPs).
      - Una conv tarda 'posiciones de salida x reuse' ciclos; una densa 'reuse'.
      - Capas en serie (latencia = suma). En dataflow real se solapan, así que
        el throughput puede ser mayor que 1/latencia.
      - Energía = MACs x pJ/MAC + bits movidos de memoria x pJ/bit.
    """
    f_hz = hw["reloj_mhz"] * 1e6
    bw, ba = hw["bits_pesos"], hw["bits_activaciones"]
    reuse = hw["reuse_factor"]
    e_mac = hw["energia_pj_por_mac"].get(bw, hw["energia_pj_por_mac"].get(8, 1.0))
    e_bit = hw["energia_pj_por_bit_bram"]

    if es_arbol:
        ciclos = resumen["profundidad_max"] + math.ceil(math.log2(max(resumen["n_arboles"], 2))) + 1
        dsp = 0
        ciclos_max_capa = ciclos
        bits_movidos = resumen["n_arboles"] * resumen["profundidad_max"] * 56
        energia_pj = resumen["n_arboles"] * resumen["profundidad_max"] * 0.2 + bits_movidos * e_bit
    else:
        ciclos, dsp, ciclos_max_capa, bits_movidos = 0, 0, 1, 0
        for c in resumen["capas"]:
            if c["pesos"]:
                mult = math.ceil(c["pesos"] / reuse)
                dsp += mult if bw > 4 else 0  # a 4 bits o menos van a LUTs
                cc = c["posiciones"] * reuse
                ciclos += cc
                ciclos_max_capa = max(ciclos_max_capa, cc)
                bits_movidos += c["macs"] * bw
            else:
                ciclos += 1  # relu/pool/bn: pocos ciclos (pipeline)
            bits_movidos += (c["entrada"] + c["salida"]) * ba
        energia_pj = resumen["macs"] * e_mac + bits_movidos * e_bit

    bits_pesos_total = resumen["memoria_pesos_kb"] * 1024 * 8
    bits_act = resumen["memoria_activaciones_pico_kb"] * 1024 * 8
    bram = math.ceil(bits_pesos_total / BRAM_BITS) + math.ceil(2 * bits_act / BRAM_BITS)

    latencia_ms = ciclos / f_hz * 1000
    energia_uj = energia_pj * 1e-6
    ips = hw["inferencias_por_segundo"]
    p_din = energia_pj * 1e-12 * ips
    res = hw["recursos"]
    est = {
        "fuente": "estimacion",
        "dsp": int(dsp), "bram_36k": int(bram),
        "uso_dsp_pct": 100 * dsp / res["dsp"], "uso_bram_pct": 100 * bram / res["bram_36k"],
        "cabe_en_fpga": bool(dsp <= res["dsp"] and bram <= res["bram_36k"]),
        "ciclos": int(ciclos), "latencia_fpga_ms": latencia_ms,
        "throughput_max_inf_s": f_hz / ciclos_max_capa,
        "energia_por_inferencia_uj": energia_uj,
        "potencia_dinamica_w": p_din,
        "potencia_total_w": hw["potencia_estatica_w"] + p_din,
        "llega_al_ritmo": bool(1000 / max(latencia_ms, 1e-9) >= ips),
    }
    return est


# ---------------------------------------------------------------------------
# Informes reales de Vivado
# ---------------------------------------------------------------------------
def leer_vivado_power(ruta):
    """Extrae potencias de un 'report_power' de Vivado (formato texto)."""
    txt = open(ruta, encoding="utf-8", errors="ignore").read()
    out = {"fuente": "vivado"}
    for clave, patron in [("potencia_total_w", r"Total On-Chip Power \(W\)\s*\|\s*([\d.]+)"),
                          ("potencia_dinamica_w", r"Dynamic \(W\)\s*\|\s*([\d.]+)"),
                          ("potencia_estatica_w", r"Device Static \(W\)\s*\|\s*([\d.]+)")]:
        m = re.search(patron, txt)
        if m:
            out[clave] = float(m.group(1))
    return out


def leer_vivado_util(ruta):
    """Extrae LUT/FF/BRAM/DSP de un 'report_utilization' de Vivado."""
    txt = open(ruta, encoding="utf-8", errors="ignore").read()
    out = {"fuente": "vivado"}
    for clave, patron in [("lut", r"\|\s*(?:CLB|Slice) LUTs\*?\s*\|\s*(\d+)"),
                          ("ff", r"\|\s*(?:CLB|Slice) Registers\s*\|\s*(\d+)"),
                          ("bram_36k", r"\|\s*Block RAM Tile\s*\|\s*([\d.]+)"),
                          ("dsp", r"\|\s*DSPs\s*\|\s*(\d+)")]:
        m = re.search(patron, txt)
        if m:
            out[clave] = float(m.group(1))
    return out


# ---------------------------------------------------------------------------
# Cuantización simulada de pesos (para ver cuánto se pierde a 8/6/4 bits)
# ---------------------------------------------------------------------------
def cuantizar_pesos(modelo, bits):
    """Copia del modelo con pesos de Conv/Linear cuantizados (simétrico, por
    canal de salida). Solo pesos: para la cuantización completa en FPGA usar
    Vitis AI (PTQ/QAT) o Brevitas/hls4ml."""
    import torch
    import torch.nn as nn
    q = copy.deepcopy(modelo)
    nivel = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for m in q.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                w = m.weight
                eje = tuple(range(1, w.dim()))
                escala = w.abs().amax(dim=eje, keepdim=True).clamp(min=1e-12) / nivel
                m.weight.copy_(torch.round(w / escala).clamp(-nivel, nivel) * escala)
    return q
