"""Catálogo de modelos.

Todos están pensados para poder llevarse a FPGA: solo usan Conv2d, Linear,
BatchNorm (se "funde" con la conv al desplegar), ReLU, MaxPool y AvgPool.
Nada de atención, LSTM ni operaciones exóticas.

  mlp        Perceptrón multicapa sobre la imagen reducida. El más simple.
  cnn        CNN pequeña clásica (conv-bn-relu-pool) x N + clasificador.
  cnn_sep    CNN con convoluciones separables en profundidad (tipo MobileNet):
             muchas menos multiplicaciones -> menos DSPs y potencia.
  cnn_doble  Dos ramas: una ve la escala lineal y otra la logarítmica; sus
             características se combinan (concatenación + producto) para
             capturar explícitamente la correlación lin/log.
  rf         Random Forest sobre características hechas a mano (baseline
             clásico, sin red neuronal; los árboles caben muy bien en FPGA).
"""
import numpy as np
import torch
import torch.nn as nn


def bloque_conv(cin, cout, k=3):
    return nn.Sequential(
        nn.Conv2d(cin, cout, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def bloque_sep(cin, cout, k=3):
    return nn.Sequential(
        nn.Conv2d(cin, cin, k, padding=k // 2, groups=cin, bias=False),  # depthwise
        nn.BatchNorm2d(cin),
        nn.ReLU(inplace=True),
        nn.Conv2d(cin, cout, 1, bias=False),                             # pointwise
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class MLP(nn.Module):
    def __init__(self, in_ch, n_clases, forma, ocultas=(64, 32), reduccion=4, dropout=0.2, **_):
        super().__init__()
        self.pool = nn.AvgPool2d(reduccion)  # reduce la imagen antes de aplanar
        n_in = in_ch * (forma[0] // reduccion) * (forma[1] // reduccion)
        capas, prev = [], n_in
        for h in ocultas:
            capas += [nn.Linear(prev, h), nn.ReLU(inplace=True), nn.Dropout(dropout)]
            prev = h
        capas.append(nn.Linear(prev, n_clases))
        self.red = nn.Sequential(*capas)

    def forward(self, x):
        return self.red(torch.flatten(self.pool(x), 1))


class CNN(nn.Module):
    def __init__(self, in_ch, n_clases, forma, canales=(8, 16, 32), kernel=3,
                 dropout=0.2, separable=False, **_):
        super().__init__()
        capas, prev = [], in_ch
        for i, c in enumerate(canales):
            # la 1ª capa siempre es normal: mezcla los canales lin y log
            if separable and i > 0:
                capas.append(bloque_sep(prev, c, kernel))
            else:
                capas.append(bloque_conv(prev, c, kernel))
            prev = c
        self.features = nn.Sequential(*capas)
        self.cabeza = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(prev, n_clases))

    def forward(self, x):
        return self.cabeza(self.features(x))


class CNNDoble(nn.Module):
    """Rama lineal + rama log. Requiere representacion = lin+log."""

    def __init__(self, in_ch, n_clases, forma, canales=(8, 16, 32), kernel=3, dropout=0.2, **_):
        super().__init__()
        if in_ch != 2:
            raise ValueError("cnn_doble necesita datos.representacion = lin+log (2 canales)")

        def rama():
            capas, prev = [], 1
            for c in canales:
                capas.append(bloque_conv(prev, c, kernel))
                prev = c
            return nn.Sequential(*capas, nn.AdaptiveAvgPool2d(1), nn.Flatten())

        self.rama_lin, self.rama_log = rama(), rama()
        f = canales[-1]
        # [lin, log, lin*log] -> el producto modela la interacción entre escalas
        self.cabeza = nn.Sequential(nn.Dropout(dropout), nn.Linear(3 * f, 32),
                                    nn.ReLU(inplace=True), nn.Linear(32, n_clases))

    def forward(self, x):
        a = self.rama_lin(x[:, 0:1])
        b = self.rama_log(x[:, 1:2])
        return self.cabeza(torch.cat([a, b, a * b], dim=1))


MODELOS_TORCH = {
    "mlp": MLP,
    "cnn": CNN,
    "cnn_sep": lambda *a, **k: CNN(*a, separable=True, **k),
    "cnn_doble": CNNDoble,
}
MODELOS_SKLEARN = {"rf"}


def construir_modelo(nombre, in_ch, n_clases, forma, params=None):
    params = dict(params or {})
    if nombre in MODELOS_SKLEARN:
        from sklearn.ensemble import RandomForestClassifier
        return RandomForestClassifier(
            n_estimators=params.get("n_arboles", 50), max_depth=params.get("profundidad", 8),
            class_weight=params.get("class_weight"), n_jobs=-1, random_state=params.get("semilla", 0))
    if nombre not in MODELOS_TORCH:
        raise ValueError(f"Modelo desconocido '{nombre}'. Opciones: {list(MODELOS_TORCH) + list(MODELOS_SKLEARN)}")
    for k in ("canales", "ocultas"):
        if k in params:
            params[k] = tuple(params[k])
    return MODELOS_TORCH[nombre](in_ch, n_clases, tuple(forma), **params)


def caracteristicas(Xr):
    """Características a mano para el Random Forest. Xr: (N, C, H, W) ya escalado."""
    feats = []
    for img in Xr:
        f = []
        for canal in img:
            H, W = canal.shape
            perfil_x = canal.sum(axis=0).reshape(16, -1).sum(axis=1) if W % 16 == 0 else canal.sum(axis=0)[:16]
            perfil_y = canal.sum(axis=1).reshape(16, -1).sum(axis=1) if H % 16 == 0 else canal.sum(axis=1)[:16]
            ys, xs = np.nonzero(canal > 0)
            n = len(ys)
            if n > 1:
                cov = np.cov(np.vstack([ys, xs]))
                geo = [n, ys.mean() / H, xs.mean() / W, ys.std() / H, xs.std() / W,
                       cov[0, 1] / (H * W), (xs.max() - xs.min()) / W, (ys.max() - ys.min()) / H]
            else:
                geo = [n] + [0] * 7
            v = canal[canal > 0]
            inten = [v.mean(), v.std(), v.max(), np.median(v)] if len(v) else [0] * 4
            f += list(perfil_x) + list(perfil_y) + geo + inten
        feats.append(f)
    return np.asarray(feats, dtype=np.float32)
