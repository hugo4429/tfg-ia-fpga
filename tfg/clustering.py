"""Clustering.

Dos usos distintos:

1) SEPARAR PATRONES DENTRO DE UNA IMAGEN (`segmentar_imagen`)
   Cada píxel encendido es un punto (fila, columna). DBSCAN agrupa los puntos
   que están cerca entre sí; cada grupo es un patrón. Así, una imagen con dos
   patrones mezclados se convierte en dos imágenes con un patrón cada una.
   - eps: distancia máxima (en píxeles) para que dos puntos sean "vecinos".
   - min_samples: puntos mínimos para formar un núcleo de cluster.
   - escala_x: si los patrones son alargados en horizontal, >1 hace que la
     distancia horizontal "pese" más (o <1 menos).
   OJO: si en el entrenamiento separas patrones, en la FPGA también habrá que
   separarlos antes de clasificar (p.ej. en el procesador ARM del Zynq).

2) EXPLORAR EL DATASET (`explorar_dataset`)
   K-means sobre las imágenes (reducidas con PCA) para ver si hay grupos
   naturales, cuántos, y si coinciden con las clases.
"""
import numpy as np
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score


def segmentar_imagen(img, umbral=0.0, eps=3.0, min_samples=4, escala_x=1.0,
                     min_puntos=10, modo="mascara"):
    """Devuelve una lista de imágenes, una por patrón encontrado.

    modo='mascara': la sub-imagen conserva la posición original del patrón
                    (recomendado: la posición puede ser información útil).
    Si no se encuentra ningún cluster válido se devuelve [img].
    """
    ys, xs = np.nonzero(img > umbral)
    if len(ys) < max(min_puntos, min_samples):
        return [img]
    coords = np.column_stack([ys, xs * escala_x]).astype(float)
    etiquetas = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(coords)
    salida = []
    for k in np.unique(etiquetas):
        if k == -1:  # ruido
            continue
        m = etiquetas == k
        if m.sum() < min_puntos:
            continue
        sub = np.zeros_like(img)
        sub[ys[m], xs[m]] = img[ys[m], xs[m]]
        salida.append(sub)
    return salida or [img]


def reducir(X, n_componentes=20, semilla=0):
    """Aplana, pasa a log (para que los puntos débiles cuenten) y aplica PCA."""
    Z = np.log1p(X.reshape(len(X), -1))
    n = min(n_componentes, Z.shape[0] - 1, Z.shape[1])
    return PCA(n_components=n, random_state=semilla).fit_transform(Z)


def explorar_dataset(X, y=None, ks=range(2, 9), semilla=0):
    """Prueba K-means con distintos k y devuelve métricas para elegir k."""
    Z = reducir(X, semilla=semilla)
    resultados = []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=semilla).fit(Z)
        r = {"k": k, "inercia": float(km.inertia_),
             "silueta": float(silhouette_score(Z, km.labels_))}
        if y is not None:
            # 1.0 = los clusters coinciden con las clases; 0 = azar
            r["ARI_vs_clases"] = float(adjusted_rand_score(y, km.labels_))
        resultados.append((r, km.labels_))
    return Z, resultados
