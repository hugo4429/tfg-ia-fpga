# TFG – Clasificador de patrones en nubes de puntos para FPGA Xilinx

Estructura completa para **preparar datos → entrenar muchos modelos → vigilarlos → evaluarlos
(precisión, coste de los errores, memoria, latencia, potencia) → compararlos**.
Todos los modelos se entrenan **desde cero** (no se usa ningún modelo/IA pre-entrenado).

Viene con un generador de **datos sintéticos** para que todo funcione desde el primer día.
Cuando tengas los datos reales, los pones en `datos/raw/<clase>/` y repites los pasos.

---

## 0. Instalación

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 1. El flujo de trabajo, paso a paso

```
datos/raw/<clase>/*.npy|png      (tus imágenes)
        │
        ▼  01_explorar_clusters.py    ← mirar los datos y ajustar el clustering
        ▼  02_preparar_dataset.py     ← split + clustering + data augmentation
datos/procesado/dataset.npz
        │
        ▼  03_lanzar_experimentos.py  ← entrena N modelos (barrido de parámetros)
runs/<estudio>/<experimento>/         (config, historial, modelo, TensorBoard)
        │        ▲
        │        └── monitor.py / TensorBoard  ← ver el progreso en vivo
        ▼  python -m evaluador        ← (se lanza solo al acabar cada entrenamiento)
runs/<estudio>/<experimento>/evaluacion/test/  (metricas.json, informe.md, gráficas)
        │
        ▼  04_comparar.py             ← ranking, Pareto, efecto de cada parámetro
runs/<estudio>/comparacion/
```

| Paso | Comando |
|---|---|
| (Solo para probar) datos falsos | `python scripts/00_generar_datos_sinteticos.py` |
| Explorar y ajustar clustering | `python scripts/01_explorar_clusters.py` → mira `datos/exploracion/*.png` |
| Construir dataset | `python scripts/02_preparar_dataset.py` |
| Lanzar experimentos | `python scripts/03_lanzar_experimentos.py configs/barrido_rapido.yaml` |
| Ver progreso | `python scripts/monitor.py runs/rapido --vigilar 5` |
| Curvas en vivo | `tensorboard --logdir runs/rapido` (abre http://localhost:6006) |
| Evaluar a mano | `python -m evaluador --run runs/rapido/0005_cnn_lin+log_s0` |
| Comparar todo | `python scripts/04_comparar.py runs/rapido` |

Todo se controla con los YAML de `configs/` — no hace falta tocar código para probar cosas.

---

## 2. Qué hace cada pieza (y por qué)

### 2.1 Clustering (`tfg/clustering.py`)
Hay dos usos diferentes de "clusterizar":

1. **Separar patrones dentro de una imagen** (lo que se usa en el dataset).
   Cada píxel con señal es un punto `(fila, columna)`. **DBSCAN** junta los puntos que están
   cerca (a menos de `eps` píxeles) y descarta los sueltos como ruido. Cada grupo → una imagen nueva
   con un solo patrón. Ventaja de DBSCAN: **no hay que decirle cuántos patrones hay**.
   Parámetros a ajustar mirando `datos/exploracion/segmentacion_ejemplos.png`:
   - `eps` pequeño → parte un patrón en trozos; grande → junta patrones distintos.
   - `min_puntos` → tamaño mínimo para que un grupo cuente como patrón.
   - `escala_x` → si los patrones son alargados en horizontal.
2. **Explorar el dataset** con K-means + PCA (`kmeans_*.png`): ¿hay grupos naturales?, ¿coinciden con
   las clases (ARI cercano a 1)? Sirve para entender los datos y para el capítulo de análisis.

> ⚠️ **Decisión de diseño importante para el TFG:** si entrenas con patrones separados, en la placa
> también tendrás que separarlos **antes** de clasificar. En un Zynq lo normal es hacer DBSCAN en el
> procesador ARM (PS) y la red en la lógica programable (PL). Coméntalo con tu tutor.
> Si una imagen trae patrones de **clases distintas**, cada trozo necesitaría su propia etiqueta
> (ahora heredan la de la imagen).

### 2.2 Data augmentation (`tfg/augmentation.py`)
Desplaza el patrón en horizontal **sin que se salga de la imagen** (calcula el margen libre).
Se hace de dos formas:
- **Offline** (`02_preparar_dataset.py`, `n_copias`): copias guardadas en el dataset.
- **Online** (`datos.desplazamiento_online` en `base.yaml`): un desplazamiento aleatorio nuevo en
  cada época → el modelo nunca ve exactamente la misma imagen.

Reglas de oro que ya respeta el código:
- **Solo se aumenta train.** Val y test son datos "reales" para medir honestamente.
- **El split se hace antes** de clusterizar/aumentar y por imagen original; si no, copias de la misma
  imagen estarían en train y test y los resultados saldrían inflados (*data leakage*).
- ⚠️ Solo es válido si la posición horizontal **no** define la clase. Si el eje X es una magnitud
  física (frecuencia, tiempo absoluto…) pregúntalo antes.

### 2.3 Escala lineal vs logarítmica (`tfg/escalas.py`)
`datos.representacion`:
- `lin`: intensidad / máximo. Solo se ven los puntos fuertes.
- `log`: log(1+x) normalizado. Se ven también los débiles.
- `lin+log`: **dos canales**. La primera convolución combina ambos píxel a píxel, así la red aprende
  la **correlación** entre las dos escalas.
- Modelo `cnn_doble`: una rama para cada escala y al final se combinan con `[lin, log, lin·log]`; el
  producto modela explícitamente la interacción. Es la forma "explicable" de capturar la correlación.

En los datos sintéticos ya se ve el efecto (CNN, 8 épocas): `lin` ≈ 0.42, `log` ≈ 0.74, `lin+log` ≈ 0.90 de accuracy.
Si tus datos son nubes de puntos crudas, también puedes poner los **ejes** en log
(`rasterizado.log_x / log_y` en `preparacion.yaml`).

### 2.4 Modelos propuestos (`tfg/modelos.py`)
Todos usan solo operaciones que se pueden sintetizar en FPGA (Conv, Dense, BatchNorm, ReLU, Pool).

| Modelo | Idea | Por qué probarlo |
|---|---|---|
| `rf` | Random Forest con características hechas a mano | **Baseline** sin redes. Si una red no le gana claramente, no compensa. Los árboles son baratísimos en FPGA (ver *conifer*). |
| `mlp` | Red densa sobre la imagen reducida | La red más simple; referencia mínima. |
| `cnn` | 3 bloques conv-BN-ReLU-pool + clasificador | El candidato principal: las convoluciones entienden formas/patrones. |
| `cnn_sep` | Convs separables (tipo MobileNet) | Mismo comportamiento con muchas menos multiplicaciones → menos DSPs y potencia. |
| `cnn_doble` | Rama lin + rama log + fusión | Captura explícita de la correlación lin/log. |

**Parámetros que propongo barrer** (ya están en `configs/barrido_completo.yaml`):

| Parámetro | Valores | Qué esperar |
|---|---|---|
| Representación | lin, log, lin+log | Probablemente lin+log gana. Es un resultado "bonito" para la memoria. |
| Tamaño (canales) | [4,8,16], [8,16,32], [16,32,64] | Curva precisión vs recursos: buscar el más pequeño que no pierde. |
| Learning rate | 3e-3, 1e-3, 3e-4 | El parámetro más influyente del entrenamiento. |
| Pesos de clase | ninguno, coste | Con `coste` las clases cuyo error es caro pesan más. |
| Pérdida | ce, focal | Focal ayuda si hay clases difíciles o desbalanceadas. |
| Optimizador | AdamW (defecto), SGD | AdamW suele converger antes; SGD a veces generaliza mejor. |
| Batch | 32, 64, 128 | Secundario; 64 va bien normalmente. |
| Cuantización | 8, 6, 4 bits | La da el evaluador: cuánta precisión se pierde al bajar bits. |
| Semillas | 0, 1, 2 | Para saber si una diferencia es real o suerte (media ± desviación). |

Recomiendo hacerlo **por fases** (no todo a la vez, son muchos experimentos):
1. Fase 1: representación × familia de modelo con parámetros razonables.
2. Fase 2: con la mejor familia, afinar lr / pérdida / pesos.
3. Fase 3: reducir tamaño y bits hasta que el coste empiece a subir → modelo final para FPGA.

### 2.5 Lo que se registra al entrenar (`tfg/entrenamiento.py`)
Por época, en `historial.csv` y TensorBoard: `train_loss`, `train_acc`, `val_loss`, `val_acc`,
`val_f1_macro`, `val_coste_medio`, `lr`, `grad_norm` (si se dispara → lr demasiado alto),
`tiempo_epoca_s`. Se guarda el **mejor** modelo según `metrica_seleccion` y se para solo si deja de
mejorar (`paciencia`, *early stopping*).

### 2.6 El evaluador (`evaluador/`) — programa independiente
```bash
python -m evaluador --run runs/estudio/<exp> [--split test] [--bits 8 6 4]
                    [--vivado-power power.rpt --vivado-util util.rpt]
```
Genera `metricas.json`, `informe.md` y gráficas. Calcula:

**Clasificación:** accuracy, balanced accuracy, precisión/recall/F1 por clase y macro/weighted,
MCC, kappa, ROC-AUC, top-2, log-loss, Brier, **ECE** (calibración: si dice 90 % ¿acierta el 90 %?),
peor recall, e **intervalos de confianza** por bootstrap.

**Errores que penalizan más** (matriz de costes en `base.yaml → costes`):
- `coste_medio`: media de `C[real, predicho]`. Es la métrica principal: con todos los errores a 1 es
  exactamente `1 − accuracy`.
- `errores_criticos`: tasa de cada confusión peligrosa que declares.
- **Decisión de mínimo coste (Bayes)**: en vez de elegir la clase más probable elige la que minimiza
  el coste esperado `argmin_j Σ_i p(i)·C[i,j]`. Baja el coste **sin reentrenar** y cuesta una
  multiplicación de matrices pequeña → se puede meter en la FPGA. El informe compara ambas decisiones.
- `confusion_coste.png` y `peores_errores.png`: dónde se va el coste y ejemplos de los errores más caros.

**Hardware:** parámetros, MACs/FLOPs, MACs y pesos **por capa**, memoria de pesos (fp32 y a N bits),
pico de activaciones, latencia en CPU (mediana y p95), y **estimación FPGA**: DSPs, BRAMs, % de uso,
si cabe, ciclos, latencia, throughput, energía por inferencia, potencia dinámica y total.
La estimación usa `configs/fpga.yaml` (**pon ahí tu placa**). Es un modelo analítico para
**comparar** modelos; los valores definitivos se obtienen sintetizando y pasando los informes de
Vivado (`report_power`, `report_utilization`) con `--vivado-power / --vivado-util`.

**Cuantización:** accuracy y coste con los pesos a 8/6/4 bits (simulado).

**Puntuación global:** suma ponderada (pesos en `fpga.yaml → puntuacion`) de coste, potencia,
latencia y memoria + **restricciones** (latencia máx., potencia máx., accuracy mínima, que quepa).
Los modelos que no las cumplen se marcan como no válidos.

### 2.7 Comparación (`04_comparar.py`)
`resultados.csv`, `ranking.md`, media±desv entre semillas, **frentes de Pareto** (coste vs energía por inferencia /
memoria / latencia: los modelos que no son peores que otro en ambas cosas a la vez) y gráficas del
efecto de cada parámetro del barrido. Son figuras que puedes llevar casi directamente a la memoria.

---

## 3. Llevar el modelo a la FPGA Xilinx (siguiente fase)

Tres caminos habituales (todos de Xilinx/AMD o compatibles):

| Herramienta | Cuándo | Comentario |
|---|---|---|
| **Vitis AI** (DPU) | Placas Zynq UltraScale+/Versal con DPU | Cuantiza el modelo PyTorch a INT8 (PTQ o QAT) y lo ejecuta en el DPU. El más "industrial". |
| **hls4ml** | Redes pequeñas y latencia muy baja | Convierte la red a HLS → IP para Vivado. El `reuse_factor` del evaluador viene de aquí. |
| **FINN + Brevitas** | Cuantización extrema (1-4 bits) | Entrenas con Brevitas (QAT) y FINN genera el acelerador. Mínima potencia. |

Pasos: elegir modelo final → (opcional) reentrenar con cuantización (QAT) → exportar (ONNX) →
sintetizar → pasar `report_power`/`report_utilization` al evaluador → comparar estimado vs real
(esto último es un buen apartado para la memoria).

---

## 4. Estructura de carpetas

```
configs/        base.yaml (experimento + matriz de costes), preparacion.yaml,
                fpga.yaml (placa + puntuación), barrido_rapido.yaml, barrido_completo.yaml
tfg/            datos.py, clustering.py, augmentation.py, escalas.py, modelos.py, entrenamiento.py
evaluador/      __main__.py (CLI), metricas.py, hardware.py, graficas.py, informe.py
scripts/        00..04 + monitor.py
datos/          raw/ (tus datos), procesado/, exploracion/
runs/           un directorio por estudio y por experimento
```

## 5. Cosas que tienes que decidir / preguntar (no las puedo saber yo)

1. **Formato de los datos reales** (¿imágenes PNG, matrices, nubes de puntos x,y,intensidad?). Si no
   encaja, solo hay que tocar `leer_fichero` en `tfg/datos.py`.
2. **Las clases y la matriz de costes**: qué confusiones son graves y cuánto. Es lo que más cambia
   qué modelo "gana". Ahora mismo tiene valores de ejemplo.
3. **La placa exacta** (modelo de FPGA) → `configs/fpga.yaml`.
4. Si el **desplazamiento horizontal** conserva la clase.
5. Si el clustering lo hará la FPGA/ARM en producción (ver 2.1).
6. Ritmo de imágenes por segundo y presupuesto de potencia → restricciones en `fpga.yaml`.
