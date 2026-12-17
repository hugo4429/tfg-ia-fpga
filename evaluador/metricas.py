"""Métricas de clasificación, incluidas las sensibles al COSTE de cada error."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, cohen_kappa_score,
                             confusion_matrix, f1_score, log_loss, matthews_corrcoef,
                             precision_recall_fscore_support, roc_auc_score)


def ece(proba, y, n_bins=10):
    """Expected Calibration Error: ¿cuando el modelo dice 90% acierta el 90%?"""
    conf, pred = proba.max(1), proba.argmax(1)
    bordes = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for a, b in zip(bordes[:-1], bordes[1:]):
        m = (conf > a) & (conf <= b)
        if m.any():
            total += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(total)


def decision_minimo_coste(proba, C):
    """Regla de Bayes: elige la clase que minimiza el coste ESPERADO.

    En lugar de 'la clase más probable', se elige argmin_j sum_i p(i) * C[i, j].
    Si confundir 'bloque' es muy caro, el modelo dirá 'bloque' con menos certeza.
    No requiere reentrenar: es un post-procesado barato (cabe en la FPGA).
    """
    return (proba @ C).argmin(1)


def metricas_basicas(y, pred, n):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "kappa": float(cohen_kappa_score(y, pred)),
    }


def metricas_coste(y, pred, C, clases, criticos):
    cm = confusion_matrix(y, pred, labels=range(len(clases)))
    coste_total = float((cm * C).sum())
    res = {
        "coste_medio": coste_total / len(y),
        "coste_total": coste_total,
        # coste máximo posible si siempre se cometiera el peor error
        "coste_medio_normalizado": coste_total / max(float(C.max(1)[y].sum()), 1e-12),
    }
    for real, predicho in criticos or []:
        if real in clases and predicho in clases:
            i, j = clases.index(real), clases.index(predicho)
            n_real = max(cm[i].sum(), 1)
            res[f"critico_{real}->{predicho}"] = {"n": int(cm[i, j]), "tasa": float(cm[i, j] / n_real)}
    return res, cm


def bootstrap_ic(y, pred, C, n=1000, semilla=0, nivel=0.95):
    """Intervalos de confianza por bootstrap: cuánto 'baila' la métrica con otro test."""
    rng = np.random.default_rng(semilla)
    accs, costes, f1s = [], [], []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        accs.append((y[idx] == pred[idx]).mean())
        costes.append(C[y[idx], pred[idx]].mean())
        f1s.append(f1_score(y[idx], pred[idx], average="macro", zero_division=0))
    a = (1 - nivel) / 2
    q = lambda v: [float(np.quantile(v, a)), float(np.quantile(v, 1 - a))]
    return {"accuracy_ic95": q(accs), "coste_medio_ic95": q(costes), "f1_macro_ic95": q(f1s)}


def evaluar_clasificacion(y, proba, clases, C, criticos=None, n_bootstrap=1000):
    n = len(clases)
    pred = proba.argmax(1)
    pred_coste = decision_minimo_coste(proba, C)

    res = metricas_basicas(y, pred, n)
    try:
        res["log_loss"] = float(log_loss(y, proba, labels=range(n)))
        res["roc_auc_ovr_macro"] = float(roc_auc_score(y, proba, multi_class="ovr",
                                                       average="macro", labels=range(n)))
    except ValueError:
        pass
    onehot = np.eye(n)[y]
    res["brier"] = float(((proba - onehot) ** 2).sum(1).mean())
    res["ece"] = ece(proba, y)
    if n > 2:
        top2 = np.argsort(-proba, 1)[:, :2]
        res["top2_accuracy"] = float((top2 == y[:, None]).any(1).mean())

    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(n), average=None, zero_division=0)
    res["por_clase"] = {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]),
                            "soporte": int(s[i])} for i, c in enumerate(clases)}
    res["peor_recall"] = float(r.min())
    res["clase_peor_recall"] = clases[int(r.argmin())]

    cost, cm = metricas_coste(y, pred, C, clases, criticos)
    res["coste"] = cost
    cost_b, cm_b = metricas_coste(y, pred_coste, C, clases, criticos)
    res["coste_con_decision_bayes"] = {**cost_b, **metricas_basicas(y, pred_coste, n)}
    if n_bootstrap:
        res["bootstrap"] = bootstrap_ic(y, pred, C, n_bootstrap)
    return res, cm, cm_b, pred
