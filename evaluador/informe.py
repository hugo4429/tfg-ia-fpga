"""Informe en Markdown de una evaluación."""


def _f(v, d=4):
    return f"{v:.{d}f}" if isinstance(v, float) else str(v)


def escribir_informe(r, ruta):
    s, c, hw = r["resumen"], r["clasificacion"], r["hardware"]
    fpga = hw["fpga"]
    L = [f"# Evaluación: `{s['run']}` ({r['split']}, {r['n_muestras']} muestras)", "",
         f"Modelo **{s['modelo']}**, representación **{s['representacion']}**", "",
         f"**Puntuación global:** {_f(s['puntuacion'])}  —  "
         + ("✅ cumple restricciones" if s["valido"] else f"❌ incumple: {', '.join(s['incumple'])}"),
         "", "## 1. Clasificación", "", "| Métrica | Valor |", "|---|---|"]
    for k in ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "mcc", "kappa",
              "roc_auc_ovr_macro", "top2_accuracy", "log_loss", "brier", "ece", "peor_recall"]:
        if k in c:
            L.append(f"| {k} | {_f(c[k])} |")
    if "bootstrap" in c:
        b = c["bootstrap"]
        L += ["", f"Intervalos de confianza 95% (bootstrap): accuracy {b['accuracy_ic95']}, "
                  f"coste medio {b['coste_medio_ic95']}, F1 macro {b['f1_macro_ic95']}"]
    L += ["", "### Por clase", "", "| Clase | Precisión | Recall | F1 | Soporte |", "|---|---|---|---|---|"]
    for k, v in c["por_clase"].items():
        L.append(f"| {k} | {_f(v['precision'], 3)} | {_f(v['recall'], 3)} | {_f(v['f1'], 3)} | {v['soporte']} |")

    L += ["", "## 2. Errores ponderados por coste", "", "| Decisión | Coste medio | Coste total | Accuracy |",
          "|---|---|---|---|",
          f"| argmax (normal) | {_f(c['coste']['coste_medio'])} | {_f(c['coste']['coste_total'], 1)} | {_f(c['accuracy'])} |",
          f"| mínimo coste (Bayes) | {_f(c['coste_con_decision_bayes']['coste_medio'])} | "
          f"{_f(c['coste_con_decision_bayes']['coste_total'], 1)} | {_f(c['coste_con_decision_bayes']['accuracy'])} |",
          "", "Errores críticos:", ""]
    for k, v in c["coste"].items():
        if k.startswith("critico_"):
            L.append(f"- `{k[8:]}`: {v['n']} casos ({100 * v['tasa']:.2f}% de esa clase)")

    m = hw["modelo"]
    L += ["", "## 3. Tamaño y coste computacional", "", "| | |", "|---|---|",
          f"| Parámetros | {m['parametros']:,} |", f"| MACs por inferencia | {m['macs']:,} |",
          f"| Memoria pesos fp32 | {_f(m['memoria_pesos_kb_fp32'], 2)} KB |",
          f"| Memoria pesos ({hw['config_fpga']['bits_pesos']} bits) | {_f(m['memoria_pesos_kb'], 2)} KB |",
          f"| Pico de activaciones | {_f(m['memoria_activaciones_pico_kb'], 2)} KB |",
          f"| Latencia CPU (mediana / p95) | {_f(hw['latencia_cpu']['latencia_cpu_ms_mediana'], 3)} / "
          f"{_f(hw['latencia_cpu']['latencia_cpu_ms_p95'], 3)} ms |",
          "", f"## 4. FPGA ({hw['config_fpga']['placa']}) — fuente: **{fpga['fuente']}**", ""]
    if fpga["fuente"] == "estimacion":
        L.append("> Estimación analítica de primer orden: sirve para COMPARAR modelos. "
                 "Los valores reales salen de Vivado (report_power / report_utilization).\n")
    L += ["| | |", "|---|---|"]
    for k in ["dsp", "uso_dsp_pct", "bram_36k", "uso_bram_pct", "lut", "ff", "cabe_en_fpga", "ciclos",
              "latencia_fpga_ms", "throughput_max_inf_s", "energia_por_inferencia_uj",
              "potencia_dinamica_w", "potencia_estatica_w", "potencia_total_w", "llega_al_ritmo"]:
        if k in fpga:
            L.append(f"| {k} | {_f(fpga[k])} |")

    if r["cuantizacion"]:
        L += ["", "## 5. Cuantización de pesos (simulada)", "", "| Bits | Accuracy | Caída | Coste medio |",
              "|---|---|---|---|"]
        for b, v in r["cuantizacion"].items():
            L.append(f"| {b} | {_f(v['accuracy'])} | {_f(v['caida_accuracy'])} | {_f(v['coste_medio'])} |")

    L += ["", "## Gráficas", ""]
    for img in ["curvas_entrenamiento", "confusion", "confusion_normalizada", "confusion_coste",
                "roc", "calibracion", "macs_por_capa", "peores_errores"]:
        L.append(f"![{img}]({img}.png)")
    with open(ruta, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
