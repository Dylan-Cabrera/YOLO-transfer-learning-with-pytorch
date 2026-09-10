# Documentación Técnica — Fine-Tuning de YOLO11 para Detección de EPP

**Proyecto:** `yolo_train` — Fine-tuning de un detector de objetos (YOLO11) sobre PyTorch vanilla
**Dataset:** `epp_taller` — detección de Elementos de Protección Personal (EPP)
**Público objetivo:** equipo de ML (mantenimiento y onboarding técnico) y evaluadores académicos (justificación de decisiones de diseño)
**Autor / mantenedor:** Dylan (dylan.cabrera@aspire-consulting.net)
**Última actualización:** [COMPLETAR: fecha de release / tag de versión]

---

## 1. Resumen y objetivo

### 1.1 Problema a resolver

El proyecto entrena un modelo de **detección de objetos** capaz de identificar Elementos de Protección Personal (EPP) — cascos, y demás clases del dataset `epp_taller` [COMPLETAR: listado completo de clases y `nc`, disponible en `dataset/epp_taller/data.yaml`] — sobre imágenes de un entorno de taller/trabajo, con el objetivo de verificar cumplimiento de normas de seguridad industrial.

### 1.2 Enfoque de Transfer Learning

Se parte de **YOLO11s** (arquitectura `DetectionModel` de Ultralytics) preentrenado sobre COCO (80 clases) y se realiza **fine-tuning completo** (no se congelan capas) sobre el dataset propio de EPP. La cabeza de detección se reinicializa automáticamente porque el número de clases del dataset (`nc`) difiere del de COCO; el resto de los pesos (backbone + neck) se transfieren tal cual y se siguen actualizando durante el entrenamiento (ver [4.2](#42-transferencia-de-pesos-y-capas-congeladasdescongeladas)).

### 1.3 Justificación del modelo base y del enfoque de entrenamiento

- **YOLO11s**: variante "small" de la familia YOLO11, elegida como balance entre velocidad de inferencia y precisión para un dataset de tamaño moderado y hardware de gama de escritorio (ver [2.3](#23-hardware)). Partir de pesos COCO acelera la convergencia porque el backbone ya sabe extraer features genéricas (bordes, texturas, formas) reutilizables para las clases de EPP.
- **PyTorch vanilla en vez del `Trainer` de Ultralytics**: se detectó una **incompatibilidad entre el `Trainer` de alto nivel de Ultralytics y la GPU integrada (Intel XPU/Arc) de la MiniPC** de desarrollo. Para poder seguir usando la aceleración de esa GPU, todo el pipeline de entrenamiento se reimplementó manualmente sobre PyTorch (loop de entrenamiento, validación, checkpointing, scheduler), reutilizando de Ultralytics únicamente las piezas de bajo nivel que sí son compatibles: la arquitectura del modelo (`DetectionModel`), el dataset/parsing de `data.yaml` y la función de NMS. Esta decisión es la razón de ser de todo el paquete `yolo_train/` y explica por qué el repositorio reimplementa manualmente partes que Ultralytics normalmente resuelve solo (loop de entrenamiento, cálculo de mAP, checkpointing, early stopping).

---

## 2. Entorno y dependencias

### 2.1 Software

| Paquete | Versión pineada | Motivo del pin |
| --- | --- | --- |
| Python | 3.12 | Requerido por el resto del stack (`.venv/lib/python3.12`) |
| `torch` | `2.8.0+xpu` | Build específica para Intel XPU — **no** la build de PyPI (CUDA) |
| `torchvision` | `0.23.0+xpu` | Ídem |
| `pytorch-triton-xpu` | `3.4.0` | Backend de Triton para XPU (no confundir con el `triton` de CUDA) |
| `ultralytics` | `8.4.130` | Arquitectura del modelo, parsing de `data.yaml`, NMS |
| `numpy` | `2.5.2` | Interpolación en el warmup (`np.interp`) |
| `opencv-python` | `5.0.0.93` | Decodificación/augmentation de imágenes |
| `torchmetrics` | `1.9.0` | Cálculo de mAP (`MeanAveragePrecision`) |
| `faster-coco-eval` | `1.8.0` | Backend de mAP (reemplaza a `pycocotools`, ver [6.2](#62-map50-95-siempre--1-best-pt-nunca-se-guardaba)) |
| `pycocotools` | `2.0.11` | Dependencia transitiva de `torchmetrics` |
| `tensorboard` | `2.21.0` | Visualización de curvas de entrenamiento |

Instalación:

```bash
uv pip install -r requirements.txt
```

> **Por qué están pineadas con `--extra-index-url`:** el paquete `torch` de PyPI es la build de CUDA. Pedir `torch` a secas hace que cualquier reinstalación reemplace la build `+xpu` por la de CUDA y arrastre ~20 paquetes `nvidia-*` más `triton`, dejando `torch.xpu.is_available()` en `False` y el entrenamiento cayendo silenciosamente a CPU. Con las versiones locales (`+xpu`) pineadas y el índice de PyTorch, el resolver de dependencias no puede elegir la build equivocada. Si en algún momento reaparecen paquetes `nvidia-*` en el entorno, es señal de que algo instaló `torch` sin pasar por `requirements.txt`.

### 2.2 Estructura del paquete

```
proyecto/
├── main.ipynb              # notebook de orquestación: config + train + tensorboard
├── requirements.txt
├── dataset/epp_taller/     # dataset en formato Ultralytics (data.yaml + train/val/test)
└── yolo_train/
    ├── __init__.py
    ├── runtime.py           # setup_multiprocessing(): workers seguros junto a la XPU
    ├── config.py            # parse_args(): todos los argumentos / hiperparámetros
    ├── device_utils.py      # get_device, de_parallel, move_batch_to_device
    ├── data.py              # build_dataloader(): dataset + DataLoader de Ultralytics
    ├── model.py             # build_model(): arquitectura + carga de pesos .pt/.yaml
    ├── optimizer.py         # build_optimizer(), cosine_lr()
    ├── engine.py            # train_one_epoch(): loop de una época de entrenamiento
    ├── metrics.py           # build_map_metric(), validate(): loop de validación + mAP
    ├── checkpoint.py        # save_checkpoint(), load_best_checkpoint(), resume
    └── train.py             # train(args): orquesta todo lo anterior, época por época
```

### 2.3 Hardware

- **GPU objetivo:** Intel XPU (Arc, GPU integrada de la MiniPC de desarrollo), vía `torch.xpu`.
- **Fallback automático a CPU:** si `torch.xpu.is_available()` es `False`, `get_device()` (`device_utils.py`) usa CPU sin fallar (ver [4.4](#44-mixed-precision-y-manejo-de-divergencia)).
- **CUDA:** no soportado por el hardware de este proyecto; el flag `--device cuda` existe en la CLI pero no fue validado en este entorno.
- **CPU obligatoria para dos operaciones puntuales**, aunque el device principal sea XPU: el **NMS** en validación y la **métrica de mAP** corren siempre en CPU (ver [6.3](#63-spam-de-nms-time-limit-exceeded-y-map50-erratico-entre-épocas)), porque en esta GPU integrada esas operaciones son ~60x más lentas que en CPU.

### 2.4 Regla de oro de arranque: `setup_multiprocessing()` antes de tocar la XPU

```python
import yolo_train
yolo_train.setup_multiprocessing()   # PRIMERO esto

import torch                          # y recién después la XPU
torch.xpu.is_available()
```

`train(args)` ya llama a `setup_multiprocessing()` como primer paso internamente. Invertir el orden manualmente (por ejemplo, importando `torch` y llamando `torch.xpu.is_available()` antes) no rompe nada de inmediato — emite un `RuntimeWarning` y el entrenamiento continúa — pero se pierde la garantía que evita los segfaults descriptos en [6.1](#61-crash-no-determinista-general-protection-fault--segfault-at-0-tras-1h-de-entrenamiento). El mecanismo completo se explica en `runtime.py` y en la bitácora de errores.

---

## 3. Pipeline de datos y preprocesamiento

### 3.1 Formato del dataset

El dataset sigue el formato estándar de Ultralytics: un `data.yaml` que declara las rutas de `train`/`val`/`test`, el número de clases (`nc`) y sus nombres, más una carpeta `images/` y `labels/` (anotaciones YOLO, bounding boxes normalizados `xywh`) por split.

```
dataset/epp_taller/
├── data.yaml
├── train/{images,labels}/
├── valid/{images,labels}/
└── test/{images,labels}/
```

`check_det_dataset(data_yaml)` (de `ultralytics.data.utils`) parsea y valida ese archivo, devolviendo un diccionario (`data_dict`) del que se extrae `nc` para construir tanto el `DataLoader` como la cabeza del modelo.

### 3.2 Transformaciones y augmentation

El augmentation (mosaic, flips, ajustes de color/HSV, etc.) es el que trae por defecto `ultralytics.data.dataset.YOLODataset`, activado únicamente para el split de entrenamiento:

```python
# yolo_train/data.py — build_dataloader()
dataset = YOLODataset(
    img_path=img_path,
    data=data_dict,
    imgsz=imgsz,
    augment=augment,            # True en train, False en val
    batch_size=batch,
    rect=(split == "val"),      # batches rectangulares solo tienen sentido sin shuffle
    cache=False,
    task="detect",
)
```

El preprocesamiento numérico final (normalización a `[0, 1]` y filtrado de cajas degeneradas) ocurre **después** de la carga, ya en el device de entrenamiento:

```python
# yolo_train/device_utils.py
def move_batch_to_device(batch, device):
    batch["img"] = batch["img"].to(device, non_blocking=True).float() / 255.0
    for k in ("cls", "bboxes", "batch_idx"):
        batch[k] = batch[k].to(device)

    # Descarta cajas con ancho/alto ~0 (ruido de anotación) antes de que
    # lleguen a la loss.
    w, h = batch["bboxes"][:, 2], batch["bboxes"][:, 3]
    valid = (w > 1e-4) & (h > 1e-4)
    if not valid.all():
        batch["bboxes"] = batch["bboxes"][valid]
        batch["cls"] = batch["cls"][valid]
        batch["batch_idx"] = batch["batch_idx"][valid]
    return batch
```

### 3.3 Partición train/val/test

La partición está fijada por la estructura de carpetas del propio dataset (`data.yaml` apunta a `train/`, `val/` y `test/`); el pipeline de entrenamiento solo consume `train` (para `train_one_epoch`) y `val` (para `validate`). El split `test` queda reservado para evaluación posterior y no es consumido por `train.py`. [COMPLETAR: proporción exacta de imágenes por split y criterio de partición utilizado al construir el dataset].

### 3.4 Configuración del `DataLoader`

```python
# yolo_train/data.py — build_dataloader()
loader = torch.utils.data.DataLoader(
    dataset,
    batch_size=batch,
    shuffle=augment,                 # shuffle en train, no en val
    num_workers=workers,
    collate_fn=YOLODataset.collate_fn,
    pin_memory=pin_memory,
    drop_last=augment,               # evita batches parciales que distorsionan BatchNorm en train
    multiprocessing_context=current_start_method(),  # 'forkserver', ver §6.1
    persistent_workers=True,         # workers vivos entre épocas
    prefetch_factor=prefetch_factor,
    worker_init_fn=_worker_init,     # apaga hilos de OpenCV + siembra RNG por worker
)
```

Valores por defecto usados en `main.ipynb` para este proyecto: `imgsz=640`, `batch=16`, `workers=8`. Notas de configuración relevantes:

- **`persistent_workers=True`**: los procesos worker se crean una única vez para todo el entrenamiento, no una vez por época. Con 8 workers para train + 8 para val sin persistencia, se creaban y destruían 16 procesos por época (~160 clonaciones a la época 10), lo que amplificaba directamente el riesgo descripto en [6.1](#61-crash-no-determinista-general-protection-fault--segfault-at-0-tras-1h-de-entrenamiento).
- **`multiprocessing_context`**: usa el método de arranque de procesos configurado por `setup_multiprocessing()` (`forkserver` por defecto), no el `fork` por defecto de Linux. Ver [6.1](#61-crash-no-determinista-general-protection-fault--segfault-at-0-tras-1h-de-entrenamiento) para el porqué.
- **`workers=0`** es útil como modo de diagnóstico: carga todo en el proceso principal sin subprocesos, más lento pero permite descartar que un problema venga de los workers.

---

## 4. Arquitectura y Fine-Tuning

### 4.1 Modelo base

`DetectionModel` (de `ultralytics.nn.tasks`), instanciado directamente como un `nn.Module` de PyTorch estándar — **sin** pasar por el `Trainer` de alto nivel de Ultralytics (ver [1.3](#13-justificación-del-modelo-base-y-del-enfoque-de-entrenamiento)). Esto da control total sobre el loop de entrenamiento a costa de tener que reimplementar manualmente la loss, la validación y el checkpointing.

### 4.2 Transferencia de pesos y capas congeladas/descongeladas

No hay capas congeladas: **todo el modelo** (backbone, neck y cabeza) permanece con `requires_grad=True` y se actualiza durante el fine-tuning. Lo que sí ocurre es una **transferencia selectiva de pesos por shape**, necesaria porque `nc` cambia entre el checkpoint COCO (80 clases) y el dataset propio:

```python
# yolo_train/model.py — build_model()
ckpt = torch.load(weights, map_location="cpu", weights_only=False)
model = DetectionModel(cfg=cfg, ch=3, nc=nc)
state_dict = ckpt["model"].float().state_dict()

# strict=False de load_state_dict solo ignora claves faltantes/sobrantes,
# NO mismatches de shape — hay que filtrarlas a mano antes.
model_state = model.state_dict()
compatible_state, skipped = {}, []
for k, v in state_dict.items():
    if k in model_state and model_state[k].shape == v.shape:
        compatible_state[k] = v
    else:
        skipped.append(k)

model.load_state_dict(compatible_state, strict=False)
```

En la práctica, las claves descartadas por mismatch de shape son las de la cabeza de detección final (`model.23.cv3.*` y equivalentes), porque su dimensión de salida depende de `nc`. El resto del backbone/neck se carga tal cual desde COCO.

> **Nota de diseño:** en el notebook original, `build_model` leía `args.box_gain`, `args.cls_gain` y `args.dfl_gain` sin recibir `args` como parámetro, porque en un notebook todas las celdas comparten el mismo namespace global. Al modularizar en archivos separados eso deja de funcionar (cada módulo tiene su propio namespace), así que `build_model` ahora recibe `args` explícitamente: `build_model(weights, nc, device, args)`.

### 4.3 Modificación de la cabeza clasificadora/detectora

La cabeza se dimensiona automáticamente al instanciar `DetectionModel(cfg=cfg, ch=3, nc=nc)` con el `nc` del dataset propio, en vez del `nc=80` de COCO. No hace falta editar manualmente la arquitectura: Ultralytics resuelve el tamaño de la cabeza de clasificación por clase (y su DFL) a partir de `nc` en tiempo de construcción. Los pesos de esa cabeza quedan con inicialización aleatoria (no se transfieren, por el filtro de shape de [4.2](#42-transferencia-de-pesos-y-capas-congeladasdescongeladas)), razón por la cual el warmup de LR ([4.4](#44-mixed-precision-y-manejo-de-divergencia)) es importante al inicio del entrenamiento.

### 4.4 Hiperparámetros de entrenamiento

**Función de pérdida:** la loss compuesta de detección de Ultralytics (`model.criterion`, instanciada vía `model.init_criterion()`), con tres componentes ponderadas — bounding box (CIoU), clasificación (BCE) y DFL (Distribution Focal Loss):

```python
# yolo_train/model.py
overrides = {"box": args.box_gain, "cls": args.cls_gain, "dfl": args.dfl_gain}
model.args = get_cfg(overrides=overrides)
model.criterion = model.init_criterion()
```

| Componente | Flag CLI | Default |
| --- | --- | --- |
| Box loss gain | `--box-gain` | `7.5` |
| Cls loss gain | `--cls-gain` | `0.5` |
| DFL loss gain | `--dfl-gain` | `1.5` |

**Optimizador:** `SGD` con Nesterov, en 3 grupos de parámetros para no regularizar de más (weight decay solo sobre pesos de convolución/lineales, nunca sobre bias ni sobre los parámetros de BatchNorm):

```python
# yolo_train/optimizer.py — build_optimizer()
optimizer = torch.optim.SGD(
    [
        {"params": g_bias, "weight_decay": 0.0},
        {"params": g_bnw,  "weight_decay": 0.0},   # pesos 1D de BatchNorm
        {"params": g_w,    "weight_decay": weight_decay},
    ],
    lr=lr0, momentum=momentum, nesterov=True,
)
```

| Hiperparámetro | Flag CLI | Default |
| --- | --- | --- |
| Learning rate inicial | `--lr0` | `0.01` |
| Momentum objetivo | (no expuesto en CLI, kwarg `momentum`) | `0.937` |
| Weight decay | (no expuesto en CLI, kwarg `weight_decay`) | `5e-4` |

**Scheduler:** *cosine annealing* manual (no `torch.optim.lr_scheduler`), aplicado como factor multiplicativo sobre `lr0`:

```python
# yolo_train/optimizer.py
def cosine_lr(epoch, epochs, lr0, lrf=0.01):
    return ((1 - math.cos(epoch * math.pi / max(epochs - 1, 1))) / 2) * (lrf - 1) + 1
```

Decae suavemente desde `1.0` (época 0) hasta `lrf=0.01` (1% del LR inicial, última época). Antes de que el cosine annealing entre en vigencia, las primeras `3 * len(train_loader)` iteraciones son de **warmup lineal** de LR (`0 → lr0`) y momentum (`0.8 → momentum objetivo`), vía `np.interp`, para evitar shocks de gradiente mientras la cabeza recién reinicializada ([4.3](#43-modificación-de-la-cabeza-clasificadoradetectora)) todavía no está calibrada.

**Mixed precision:** `torch.amp.GradScaler` + `torch.autocast`, habilitados únicamente cuando `device_type == "xpu"` (en CPU no aportan beneficio y se desactivan). El orden `unscale_` → `clip_grad_norm_(max_norm=10.0)` → `step` es intencional: el clipping debe operar sobre gradientes reales, no escalados por el `GradScaler`.

**Guarda contra divergencia (NaN/Inf):** si la loss no es finita, el batch se descarta **antes** del backward (para no corromper pesos ni el momentum del optimizador). Tras 3 batches consecutivos así, se restauran los pesos y el estado del optimizador desde `last.pt` y se reduce el LR a la mitad de forma permanente (`lr_damping`), ver `engine.py`.

---

## 5. Entrenamiento y evaluación

### 5.1 Bucle de entrenamiento y validación

`train(args)` (`train.py`) orquesta todo el flujo, época por época:

```python
for epoch in range(start_epoch, args.epochs):
    lr_scale = cosine_lr(epoch, args.epochs, args.lr0)

    train_one_epoch(model, train_loader, optimizer, scaler, device, device_type,
                     epoch, args.epochs, args.lr0, momentum_target, warmup_iters,
                     args.log_interval, lr_scale, writer, save_dir)

    val_loss, map_50, map_50_95 = validate(model, val_loader, map_metric, nc,
                                            device, device_type,
                                            conf_thres=args.conf_thres)

    save_checkpoint(save_dir / "last.pt", epoch, model, optimizer, map_50_95,
                     best_map=best_map, scaler=scaler)

    if map_50_95 > best_map + MIN_DELTA:
        best_map = map_50_95
        save_checkpoint(save_dir / "best.pt", epoch, model, optimizer, map_50_95,
                         best_map=best_map, scaler=scaler)
        patience_counter = 0
    else:
        patience_counter += 1
        if patience_counter >= PATIENCE:
            break   # early stopping
```

**Validación por época** (`metrics.validate`): forward + loss (para comparar train vs. val), seguido de NMS y cálculo de mAP@50 / mAP@50-95 con `torchmetrics`. Ver [6.2](#62-map50-95-siempre--1-best-pt-nunca-se-guardaba) y [6.3](#63-spam-de-nms-time-limit-exceeded-y-map50-erratico-entre-épocas) para los detalles no obvios de esta implementación (backend de mAP, device del NMS, desnormalización de coordenadas).

**Early stopping:** contador (`patience_counter`) que corta el entrenamiento si el `mAP@50-95` de validación no mejora en `PATIENCE = 20` épocas consecutivas (mejora mínima `MIN_DELTA = 1e-4`), para evitar sobreajuste y cómputo innecesario una vez que el modelo dejó de progresar. Un `mAP` inválido (`-1`, ver [6.2](#62-map50-95-siempre--1-best-pt-nunca-se-guardaba)) **no** cuenta como "sin mejora": contarlo haría saltar el early stopping por un problema de instrumentación y no por falta de progreso real.

**TensorBoard:** se loguean, por batch (`Train/box_loss`, `Train/cls_loss`, `Train/dfl_loss`, `Train/learning_rate`) y por época (`Val/total_loss`, `Val/box_loss`, `Metrics/mAP_50`, `Metrics/mAP_50_95`), vía `torch.utils.tensorboard.SummaryWriter`. Visualización:

```bash
tensorboard --logdir=runs_vanilla/train/logs
```

### 5.2 Guardado y carga de checkpoints (`.pt`)

Cada checkpoint (`checkpoint.py`) persiste modelo, optimizador, `GradScaler` y las métricas de mAP asociadas:

```python
ckpt = {
    "epoch": epoch,
    "model": de_parallel(model).state_dict(),
    "optimizer": optimizer.state_dict(),
    "map": map_50_95,
    "best_map": best_map,
    "scaler": scaler.state_dict(),
}
torch.save(ckpt, path)
```

- **`last.pt`**: se sobrescribe en **todas** las épocas, también sirve como fuente para restaurar el modelo si la loss diverge ([4.4](#44-mixed-precision-y-manejo-de-divergencia)).
- **`best.pt`**: solo se escribe cuando el `mAP@50-95` mejora sobre el mejor visto hasta el momento (criterio detallado en [5.3](#53-criterio-de-mejor-modelo-map-en-vez-de-loss)).
- **`--resume`**: reanuda un entrenamiento interrumpido leyendo `last.pt` (época, `best_map`, estado del optimizador y del `scaler`), evitando perder todo el progreso corrido ante un crash (ver [6.4](#64-un-crash-costaba-todas-las-épocas-corridas)).
- Al finalizar el entrenamiento (por agotar épocas o por early stopping), se recargan en `model` los pesos de `best.pt`, no los de la última época corrida.

### 5.3 Criterio de "mejor modelo": mAP en vez de loss

Se modificó el criterio para guardar `best.pt`: originalmente se basaba en la **baja de la loss de validación**; ahora se basa en la **subida del mAP@50-95**.

- **Justificación:** la loss de validación mide el error matemático que ocurre durante la optimización de los pesos, y puede fluctuar mientras la precisión real (medida por la superposición entre bounding boxes predichos y reales) sigue subiendo. Con el criterio anterior, `best.pt` podía terminar guardando pesos no óptimos e ignorando una mejora real del modelo.
- Con `mAP@50-95` como criterio, se evalúa directamente el cruce (IoU) entre las cajas predichas y las cajas reales sobre el conjunto de validación (imágenes nuevas, separadas de las de entrenamiento), asegurando que `best.pt` refleje siempre los pesos más precisos en la tarea real de detección, no solo los de menor error de optimización.

### 5.4 Métricas finales

[COMPLETAR: métricas finales reportadas sobre el split de test, no solo de validación]

Como referencia, el último checkpoint `best.pt` disponible localmente en `runs_vanilla/train/` (run de desarrollo, **no necesariamente representativo del run final del proyecto**) quedó en:

| Checkpoint | Época | mAP@50-95 (val) |
| --- | --- | --- |
| `best.pt` | 14 | `0.5103` |
| `last.pt` (al momento de la captura) | 19 | `0.5090` |

`mAP@50` por separado y métricas sobre el split `test` no quedan persistidas en el checkpoint (solo se guarda `mAP@50-95`); para reportarlas hay que recalcularlas corriendo `validate()` sobre el split correspondiente o leerlas de los logs de TensorBoard (`Metrics/mAP_50`). [COMPLETAR: exactitud/mAP final oficial del proyecto y métricas sobre test].

---

## 6. Bitácora de Errores y Resoluciones (Troubleshooting & Post-Mortem)

### 6.1 Crash no determinista (`general protection fault` / `segfault at 0`) tras ~1h de entrenamiento

**Error / comportamiento observado:** el entrenamiento moría de forma no determinista, en promedio después de ~1 hora corriendo, con un `general protection fault` o `segfault at 0` dentro de `libtorch`, típicamente en un límite de época.

**Causa raíz:** los workers del `DataLoader` se creaban con el método de arranque por defecto de Linux, `fork()`, que clona el proceso padre entero (memoria, descriptores de archivo, mapeos de dispositivo), pero solo el hilo que llama a `fork()`. El problema es que inicializar la XPU (basta con `torch.xpu.is_available()`) carga en el proceso el runtime de Intel (`libze_loader`, `libsycl`, `libur`, `libigdrcl`, `libigc`), levanta hilos de fondo del driver y abre descriptores contra `/dev/dri/renderD*`. Si después de eso se hace `fork()`, cada worker nace con una copia del contexto de Level Zero cuyos hilos de fondo ya no existen y con descriptores/mapeos **compartidos** contra la GPU — un estado inválido. El worker podía funcionar un rato (solo hace trabajo de CPU: leer imágenes y aplicar augmentation), pero al terminar la época y morir, su teardown liberaba objetos del runtime de Intel que el proceso padre seguía usando, dejándolo con punteros colgados que eventualmente causaban el crash. Python 3.12 incluso detecta y avisa de esta situación (`DeprecationWarning: This process is multi-threaded, use of fork() may lead to deadlocks in the child`).

**Solución aplicada:**
1. Primer intento: cambiar el método de arranque de los workers a **`spawn`**, para levantar un intérprete de Python nuevo y limpio en vez de clonar el proceso padre. **No funcionó en este entorno**: los workers morían con `SIGABRT` al arrancar, además de exigir el guard `if __name__ == "__main__":` en todo script de entrada.
2. Solución final: **`forkserver`**. Se levanta un proceso servidor limpio *antes* de tocar la GPU, y los workers se clonan de ese servidor — no del proceso de entrenamiento — por lo que nunca heredan el contexto de la XPU. Implementado en `yolo_train/runtime.py::setup_multiprocessing()`, con precondición estricta: debe llamarse antes de la primera operación con la XPU (ver [2.4](#24-regla-de-oro-de-arranque-setup_multiprocessing-antes-de-tocar-la-xpu)). Medido en este proyecto (8 workers, 6 épocas): `fork` → 48 avisos de fork inseguro; `forkserver` → 0.
3. Complementariamente, se activó `persistent_workers=True` en el `DataLoader` (ver [3.4](#34-configuración-del-dataloader)), para minimizar la cantidad de veces que se clonan procesos nuevos durante todo el entrenamiento.

```python
# yolo_train/runtime.py
DEFAULT_START_METHOD = "forkserver"

def setup_multiprocessing(method=DEFAULT_START_METHOD, preload=DEFAULT_PRELOAD):
    ...
    ctx = mp.get_context(method)
    if method == "forkserver":
        ctx.set_forkserver_preload(list(preload))
        from multiprocessing import forkserver
        forkserver.ensure_running()   # arranca el servidor MIENTRAS el proceso está limpio
    _configured = method
    return _configured
```

### 6.2 `mAP@50-95` siempre `-1.0000`, `best.pt` nunca se guardaba

**Error / comportamiento observado:** `mAP@50-95` reportaba sistemáticamente `-1.0000` en cada época (mientras `mAP@50` sí daba valores razonables), por lo que `best.pt` nunca se guardaba y, al no detectarse ninguna mejora, el early stopping saltaba directo a la época 20.

**Causa raíz:** el backend por defecto de `torchmetrics.detection.MeanAveragePrecision` (`pycocotools`) espera los umbrales estándar de COCO para `max_detection_thresholds` (`[1, 10, 100]`). Al pedir umbrales distintos de esos, `pycocotools` busca en su tabla interna de resultados la fila `maxDets=100` y, si no existe (porque se pidió otro valor, en este proyecto `300` — el `max_det` real de Ultralytics), devuelve el valor centinela `-1` para `map`, aunque `map_50` sí siga calculándose bien por no depender de esa fila.

**Solución aplicada:** cambiar el backend de la métrica de `pycocotools` a **`faster_coco_eval`**, que sí respeta los umbrales de detección pedidos (y de paso es más rápido):

```python
# yolo_train/metrics.py
MAX_DETECTION_THRESHOLDS = [1, 10, 300]  # 300 = max_det real de Ultralytics

metric = MeanAveragePrecision(
    iou_type="bbox",
    max_detection_thresholds=MAX_DETECTION_THRESHOLDS,
    backend="faster_coco_eval",
)
```

Un `mAP@50-95 = -1` residual sigue tratándose explícitamente como "no se pudo calcular" (no como "el modelo predice mal"): esa época no cuenta ni para `best.pt` ni para el contador de early stopping (ver [5.1](#51-bucle-de-entrenamiento-y-validación)), y se emite una advertencia por consola para que el problema no pase desapercibido.

### 6.3 Spam de `NMS time limit exceeded` y mAP@50 errático entre épocas

**Error / comportamiento observado:** durante la validación se veía spam repetido de avisos de `NMS time limit exceeded`, y el `mAP@50` fluctuaba de forma errática de una época a otra sin relación aparente con el progreso real del entrenamiento.

**Causa raíz:** el NMS (Non-Maximum Suppression) de Ultralytics se estaba ejecutando en la XPU, donde resultó **~60 veces más lento que en CPU** (medido con predicciones reales de este modelo: batch de 16, 9261 anchors → 12.54s/batch en XPU vs. 0.21s/batch en CPU, proyectado a ~903s vs. ~15s sobre 1152 imágenes). Esto no era solo un problema de velocidad: `non_max_suppression` de Ultralytics corta por tiempo (límite de `2.0 + max_time_img * batch` segundos) y, al excederlo, corta el bucle de imágenes — las imágenes restantes del batch se devuelven **sin ninguna detección**. Corriendo en la XPU se excedía ese límite en casi todos los batches, así que la mayoría de las imágenes entraba al cómputo de mAP como si el modelo no hubiera predicho nada, lo que explicaba tanto el spam de avisos como el mAP errático (no reflejaba la calidad real del modelo, sino cuántas imágenes alcanzaban a pasar el NMS a tiempo).

**Solución aplicada:** forzar el NMS a correr siempre en **CPU** (`NMS_DEVICE = "cpu"`), transfiriendo las predicciones ahí antes de aplicarlo. Como la métrica de mAP también vive en CPU (ver más abajo), esta transferencia no agrega costo extra: los tensores tenían que viajar a CPU de todos modos. Se mantiene además un límite de tiempo holgado (`NMS_MAX_TIME_IMG = 5.0`) como red de seguridad, para que un caso patológico falle de forma ruidosa (aviso en consola) en vez de devolver imágenes vacías en silencio:

```python
# yolo_train/metrics.py
NMS_DEVICE = "cpu"
NMS_MAX_TIME_IMG = 5.0

preds_nms = non_max_suppression(
    preds_raw.detach().to(NMS_DEVICE).float(),  # se transfiere y se castea recién acá
    conf_thres=conf_thres, iou_thres=iou_thres, nc=nc,
    max_det=max_det, max_time_img=NMS_MAX_TIME_IMG,
)
```

Adicionalmente, la métrica de mAP se instancia deliberadamente en **CPU** (`build_map_metric`, sin mover a la XPU): el cálculo real corre en NumPy dentro del backend de COCO, así que tenerla en la XPU solo agregaría transferencias y allocaciones innecesarias.

Para que `torchmetrics` pueda comparar predicciones contra ground truth, además fue necesario **desnormalizar las coordenadas** del ground truth (vienen en formato `xywh` normalizado `[0, 1]` desde el `DataLoader`) y convertirlas a píxeles absolutos en formato `xyxy`, igual que las predicciones tras el NMS:

```python
# yolo_train/metrics.py — dentro de validate()
bboxes_gt = xywh2xyxy(bboxes_gt)          # xywh normalizado -> xyxy normalizado
bboxes_gt[:, [0, 2]] *= img_w             # -> píxeles absolutos
bboxes_gt[:, [1, 3]] *= img_h
```

### 6.4 Un crash costaba todas las épocas corridas

**Error / comportamiento observado:** cualquier crash o interrupción del proceso de entrenamiento (por ejemplo, los del punto [6.1](#61-crash-no-determinista-general-protection-fault--segfault-at-0-tras-1h-de-entrenamiento), o simplemente cortar el proceso) obligaba a reiniciar el entrenamiento completo desde la época 0, perdiendo todo el cómputo ya invertido.

**Causa raíz:** no existía ningún mecanismo para reanudar un entrenamiento interrumpido — el estado del modelo, del optimizador y del progreso de early stopping solo vivía en memoria del proceso.

**Solución aplicada:** flag `--resume`, que reanuda el entrenamiento leyendo `last.pt` del run (`{project}/{name}/last.pt`): restaura pesos del modelo, estado del optimizador (momentum, buffers), estado del `GradScaler` de mixed precision, la época por la que continuar y el mejor `mAP` conocido (para no pisar `best.pt` con un modelo peor tras reanudar):

```python
# yolo_train/checkpoint.py
def load_checkpoint_for_resume(path, model, optimizer, device, scaler=None):
    if not path.exists():
        return 0, float("-inf")   # arranca de cero
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    start_epoch = int(ckpt.get("epoch", -1)) + 1
    best_map = float(ckpt.get("best_map", ckpt.get("map", float("-inf"))))
    return start_epoch, best_map
```

### Resumen de fallas conocidas

| Síntoma | Causa | Resuelto en |
| --- | --- | --- |
| `general protection fault` / `segfault at 0` en un límite de época | Workers del `DataLoader` creados con `fork()`, heredando el contexto de la XPU | `runtime.py` — `forkserver` ([6.1](#61-crash-no-determinista-general-protection-fault--segfault-at-0-tras-1h-de-entrenamiento)) |
| `spawn` como alternativa a `fork` | Workers morían con `SIGABRT` al arrancar en este entorno | `runtime.py` — se descartó `spawn`, se usó `forkserver` ([6.1](#61-crash-no-determinista-general-protection-fault--segfault-at-0-tras-1h-de-entrenamiento)) |
| `mAP@50-95` siempre `-1.0000`, `best.pt` nunca se guardaba, early stopping saltaba a la época 20 | Backend `pycocotools` devuelve `-1` con `max_detection_thresholds` no estándar | `metrics.py` — backend `faster_coco_eval` ([6.2](#62-map50-95-siempre--1-best-pt-nunca-se-guardaba)) |
| Spam de `NMS time limit exceeded` y mAP@50 errático entre épocas | NMS corriendo en la XPU (~60x más lento que en CPU), excedía su límite de tiempo y devolvía imágenes sin detecciones | `metrics.py` — NMS forzado a CPU ([6.3](#63-spam-de-nms-time-limit-exceeded-y-map50-errático-entre-épocas)) |
| Un crash costaba todas las épocas corridas | No existía forma de reanudar el entrenamiento | `checkpoint.py` — flag `--resume` ([6.4](#64-un-crash-costaba-todas-las-épocas-corridas)) |
| `best.pt` podía guardar pesos subóptimos pese a mejoras reales de precisión | Criterio de "mejor modelo" basado en la baja de la loss de validación, que no siempre correlaciona con mejor mAP | `train.py` — criterio cambiado a subida de mAP@50-95 ([5.3](#53-criterio-de-mejor-modelo-map-en-vez-de-loss)) |

---

## Apéndice A — Referencia de argumentos de CLI (`config.parse_args`)

| Flag | Default | Descripción |
| --- | --- | --- |
| `--data` | `./proyecto/dataset/epp_taller/data.yaml` | Ruta al `data.yaml` del dataset |
| `--weights` | `yolo11s.pt` | Pesos preentrenados (`.pt`) o arquitectura (`.yaml`) |
| `--epochs` | `50` | Número máximo de épocas |
| `--imgsz` | `640` | Tamaño de imagen de entrada (px) |
| `--batch` | `16` | Tamaño de batch |
| `--workers` | `0` | Workers del `DataLoader` |
| `--lr0` | `0.01` | Learning rate inicial (post-warmup) |
| `--device` | `xpu` | Device deseado (`xpu`, `cuda`, `cpu`); cae a CPU si no está disponible |
| `--project` | `runs_vanilla` | Carpeta raíz de checkpoints/logs |
| `--name` | `train` | Subcarpeta del run dentro de `--project` |
| `--log-interval` | `20` | Cada cuántos batches se loguea el progreso |
| `--resume` | `False` | Reanuda desde `last.pt` del run |
| `--start-method` | `forkserver` | Método de arranque de workers (`forkserver`/`spawn`/`fork`) |
| `--conf-thres` | `0.001` | Umbral de confianza del NMS en validación |
| `--box-gain` | `7.5` | Peso de la loss de bounding box |
| `--cls-gain` | `0.5` | Peso de la loss de clasificación |
| `--dfl-gain` | `1.5` | Peso de la loss DFL |

## Apéndice B — Uso rápido

```python
# Notebook (main.ipynb) — orden obligatorio
import yolo_train
yolo_train.setup_multiprocessing()
import torch  # recién ahora

from yolo_train.config import parse_args
from yolo_train.train import train

args = parse_args([
    "--data", "./dataset/epp_taller/data.yaml",
    "--weights", "./model/yolo11s.pt",
    "--epochs", "50", "--imgsz", "640", "--batch", "16", "--workers", "8",
    "--lr0", "0.01", "--device", "xpu",
    "--project", "runs_vanilla", "--name", "train",
])
train(args)
```

```bash
# Línea de comandos, sin notebook
python run.py --data epp_taller/data.yaml --epochs 50 --device xpu
tensorboard --logdir=runs_vanilla/train/logs
```

---

## Apéndice C — Post-mortem abierto: crash del 2026-09-09 (sin resolver)

> **Estado: diagnosticado, sin corregir.** Las soluciones de esta sección son *propuestas*, no cambios ya aplicados al código. A diferencia de la bitácora de la sección [6](#6-bitácora-de-errores-y-resoluciones-troubleshooting--post-mortem), que documenta fallas cerradas, este apéndice describe un crash que sigue vivo en el código actual.
>
> **Importante:** el síntoma es *idéntico* al de [6.1](#61-crash-no-determinista-general-protection-fault--segfault-at-0-tras-1h-de-entrenamiento) (`general protection fault` en un límite de época), pero **la causa es distinta**. La corrección de 6.1 (`forkserver`) sigue funcionando correctamente — se verificó empíricamente, ver [C.2](#c2-qué-se-descartó-y-con-qué-evidencia). Este es un segundo problema que quedó tapado por el primero.

### C.1 Síntoma

Un run de 50 épocas lanzado desde `main.ipynb` a las 22:28 murió a las 23:17, matando el kernel de Jupyter sin traceback de Python:

```
23:17:51.438 [error] Disposing session as kernel process died ExitCode: undefined

[Wed Sep  9 23:17:50 2026] traps: python[13968] general protection fault
    ip:74ed6716e556 sp:7ffcdb5c8e68 error:0
    in libtorch_python.so[36e556,74ed66f76000+b8c000]
```

Configuración del run: `--batch 16 --imgsz 640 --workers 8 --device xpu`, 262 batches por época.

### C.2 Qué se descartó (y con qué evidencia)

| Sospecha | Veredicto | Evidencia |
| --- | --- | --- |
| **Out-of-memory** | Descartado | No hay ningún `oom-kill` ni `Killed process` en el log del kernel. La línea de `systemd-oomd.socket` que aparece junto al crash es ruido del arranque del sistema (20:26:28), casi 3 h antes. Además, un OOM-kill es `SIGKILL`, nunca un `general protection fault`. La máquina tenía 20 Gi disponibles y 8 Gi de swap sin tocar. |
| **Cuelgue / reset de la GPU** | Descartado | Ni un solo `i915 ... reset`, `GPU hang` ni error de Level Zero en `dmesg`. El crash es el único evento anómalo de todo el log. |
| **Regresión de [6.1](#61-crash-no-determinista-general-protection-fault--segfault-at-0-tras-1h-de-entrenamiento) (`fork()` heredando el contexto XPU)** | Descartado | Ver la prueba de abajo: el proceso servidor de `forkserver` precarga `torch` y `ultralytics.data.dataset`, y **ninguno de los dos carga el runtime de la GPU**. Los workers se clonan de un proceso genuinamente limpio, que es exactamente lo que `runtime.py` promete. |

La prueba que cierra la tercera fila — se instrumentó el mismo preload que usa `DEFAULT_PRELOAD`, mirando los marcadores de `/proc/self/maps` que `runtime.gpu_driver_loaded()` busca:

```
baseline            : []                                          threads: 1
after import torch  : []                                          threads: 1
after ultralytics   : []                                          threads: 1
after xpu.is_avail  : ['libze_loader', 'libigdrcl', 'libigc']      threads: 1
```

El driver Intel aparece recién en el primer `torch.xpu.*`, ya fuera del preload. La mitigación de 6.1 está intacta.

### C.3 Dónde murió el proceso: del `ip` del kernel al símbolo

El mensaje de `traps:` trae la dirección de la instrucción que falló. El formato del kernel es `in <objeto>[<offset de fichero del ip>,<base del mapeo>+<tamaño>]`, así que el offset dentro del `.so` es **`0x36e556`**. Para traducirlo a una dirección virtual hay que ubicar el segmento `PT_LOAD` ejecutable que lo contiene:

```
$ readelf -lW libtorch_python.so | grep LOAD
  LOAD  0x000000  0x0000000000000000  ...  R
  LOAD  0x176000  0x0000000000176000  0xb8bb5d  R E     <-- contiene 0x36e556
  LOAD  0xd02000  0x0000000000d02000  ...  R
  LOAD  0x10d16a8 0x00000000010d26a8  ...  RW
```

En ese segmento `p_offset == p_vaddr`, así que la dirección virtual del fault es también `0x36e556`. El `.eh_frame` da los límites exactos de la función que la contiene (`0x36e510`–`0x36e562`, fault en `+0x46`), y el desensamblado la identifica:

```asm
000000000036e510 <c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>::reset_()>:
  36e510:  mov    (%rdi),%rax
  36e513:  cmp    0xd805f6(%rip),%rax     # c10::UndefinedTensorImpl::_singleton
  36e51a:  je     36e523
  36e51c:  lock subl $0x1,0x8(%rax)       ; --refcount
  36e521:  je     36e528                  ; llegó a cero -> destruir
  ...
  36e54a:  mov    (%rbx),%rdi             ; rdi = TensorImpl*
  36e54d:  test   %rdi,%rdi
  36e550:  je     36e560
  36e552:  mov    (%rdi),%rax             ; rax = puntero a la vtable del objeto
  36e555:  pop    %rbx
  36e556:  mov    0x8(%rax),%rax          ; <<< FAULT: leer vtable[1] (deleting dtor)
  36e55a:  jmp    *%rax                   ; llamada virtual al destructor
```

**Interpretación:** el refcount de un `TensorImpl` bajó a cero y, al ir a invocar su destructor virtual, el puntero a la vtable leído *del propio objeto* era basura.

El detalle que importa es **por qué es un `general protection fault` y no un segfault común**: un GP fault en un `mov` de memoria significa que la dirección era **no canónica** (bits altos inconsistentes), no simplemente inválida. Si el objeto estuviera meramente liberado y puesto a cero, se vería `segfault at 0`. Que el vptr sea basura arbitraria indica que **el bloque de heap ya fue reutilizado por otra asignación**.

O sea: **use-after-free de un Tensor.** Alguien soltó una referencia que no le pertenecía, el objeto se destruyó antes de tiempo, el allocator reutilizó su memoria, y un handle rezagado intentó destruirlo de nuevo sobre datos ajenos.

Que el frame esté en `libtorch_python.so` (y no en `libtorch_cpu.so`) acota más: la liberación venía por el camino de los *bindings* de Python, es decir un tensor siendo recolectado desde Python.

### C.4 Cuándo murió: en el último batch de la época

Los tfevents del proceso que crasheó (`events.out.tfevents.1789003732.minipc-XT15-Max.13968.0`, PID 13968 — el mismo del `traps:`) fechan el crash con precisión:

| Evento | Momento |
| --- | --- |
| Última validación registrada (época 9, `step=8`) | 23:13:30 |
| Último log de entrenamiento (`step=2618`) | 23:17:49.152 |
| `general protection fault` | 23:17:50 |

La aritmética ubica ese `step` dentro de la época:

- 262 batches por época; la época 10 (índice 9) cubre los `global_iter` 2358 – 2619.
- `2618 − 9 × 262 = 260` → el último log corresponde al batch **261 de 262** (se loguea cada `log_interval=20`).
- Ritmo del run: 259 s para 261 batches ≈ **1 s/batch**. El crash cae ~0.85 s después → **batch 262 de 262**.

**El proceso murió justo al agotarse el iterador de la época, no en medio del cómputo.** Ese punto no es casual: al terminar la época, `_MultiProcessingDataLoaderIter._reset()` descarta de golpe todos los batches prefetcheados. Con `workers=8` y `prefetch_factor=2` son **hasta 16 batches de tensores en memoria compartida liberados en una ráfaga**, mientras el hilo `pt_data_pin` sigue procesando elementos en vuelo.

También explica por qué es tan difícil de reproducir: es una ventana de carrera de milisegundos que se abre una vez por época. Un run anterior (2026-09-07, PID 36973) llegó sin problemas a la época 19 con la misma configuración.

### C.5 Causa raíz

Con la corrección de 6.1 en pie, lo que queda es **la otra mitad del mismo problema: el ciclo de vida de los tensores compartidos entre los workers y el proceso padre, con la XPU de por medio.**

Tres hilos del proceso padre manipulan tensores simultáneamente:

1. el bucle de entrenamiento (hilo principal);
2. el hilo `pt_data_pin` del `train_loader`;
3. el hilo `pt_data_pin` del `val_loader` — porque en `build_dataloader()` **ambos** loaders se crean con `pin_memory=True`.

Todos ellos operan sobre storages en `/dev/shm` producidos por **16 procesos worker persistentes** (8 por loader), con la estrategia de compartición `file_descriptor`. En el límite de época esa actividad de liberación se concentra en un instante.

Y el pinneo sobre XPU es terreno poco rodado. Como `pin_memory_device='xpu'` [no está soportado en el backend XPU upstream](https://github.com/pytorch/pytorch/issues/126491), el `DataLoader` deja `_pin_memory_device = None` y termina llamando a `Tensor.pin_memory(None)`, que resuelve al allocator host del acelerador actual — un camino [bastante menos ejercitado que el equivalente de CUDA](https://github.com/pytorch/pytorch/issues/124908).

A esto se suma un problema propio del código del proyecto, en `device_utils.move_batch_to_device()`:

```python
batch["img"] = batch["img"].to(device, non_blocking=True).float() / 255.0
```

Esa línea lanza una copia host→device **asíncrona** y acto seguido reasigna `batch["img"]`, **soltando la última referencia al tensor pinneado de origen mientras la copia todavía puede estar en vuelo**. En CUDA el *caching host allocator* protege este patrón registrando un evento en el stream antes de devolver el bloque al pool; en XPU esa garantía es mucho más reciente y no está igual de asentada.

**Nivel de confianza.** El mecanismo (use-after-free de un tensor durante el teardown del `DataLoader`) está probado por el desensamblado y por el timing. Señalar la línea exacta dentro de PyTorch requeriría un core dump, que no se capturó: `ulimit -c` está en `0` y apport no registró el proceso (ver [C.7](#c7-instrumentación-para-capturar-el-próximo-crash)).

### C.6 Soluciones sugeridas

#### 1. Desactivar `pin_memory` y `non_blocking` — prioridad alta, costo nulo

**En esta máquina no aportan absolutamente nada.** La GPU es una **iGPU Meteor Lake** (`Intel(R) Graphics [0x7d51]`, driver `i915`, `total_memory=28779MB` recortados de los 30 Gi de RAM del sistema). Host y device son la misma memoria física: no hay transferencia por PCIe que acelerar, que es la única razón por la que existe la memoria *pinned*.

Medición con el tamaño de batch real del proyecto (16 × 3 × 640 × 640, 60 iteraciones tras warmup):

| `pin_memory` | `non_blocking` | ms/batch |
| --- | --- | --- |
| `False` | `False` | 4.57 |
| `False` | `True` | 5.06 |
| `True` | `False` | 4.40 |
| `True` | `True` | **4.36** |

La diferencia entre el mejor y el peor caso es de **0.7 ms**, sobre un paso de entrenamiento de ~1000 ms: **menos del 0.1%**. Es riesgo de concurrencia puro, sin contrapartida medible.

```python
# yolo_train/data.py — build_dataloader(), cambiar el default
pin_memory: bool = False,

# yolo_train/device_utils.py — move_batch_to_device()
batch["img"] = batch["img"].to(device).float() / 255.0   # sin non_blocking=True
```

Esto elimina de una vez los dos hilos `pt_data_pin`, el allocator host de XPU y la copia asíncrona sobre un buffer sin dueño.

#### 2. Reducir los workers, sobre todo los de validación — prioridad media

En `train.train()` ambos loaders reciben el mismo `args.workers`, así que con `--workers 8` quedan **16 procesos persistentes vivos durante todo el entrenamiento** para un dataset de 255 MB / 5965 imágenes — y los 8 del `val_loader` están ociosos durante toda la fase de train.

```python
# yolo_train/train.py
train_loader, data_dict = build_dataloader(..., workers=args.workers, augment=True)
val_loader, _ = build_dataloader(..., workers=min(args.workers, 2), augment=False)
```

Con `--workers 4` en train y 2 en val, la superficie de tensores compartidos baja a la cuarta parte.

#### 3. Confirmar el diagnóstico antes de tocar nada — `--workers 0`

Un run con `--workers 0` elimina por completo los tensores de memoria compartida, los procesos worker y los hilos de pin: todo pasa por el hilo principal. Es más lento, pero **determinista**. Si aguanta las 50 épocas, queda probado que el problema vive en la ruta de los workers y no en el cómputo XPU.

#### 4. Alternativa si hicieran falta muchos workers — `file_system`

Si en el futuro se necesita subir los workers, `torch.multiprocessing.set_sharing_strategy("file_system")` cambia el mecanismo de compartición y evita el esquema de refcounting por descriptor de archivo. Tiene la contra conocida de poder dejar ficheros huérfanos en `/dev/shm` si el proceso muere de forma abrupta.

### C.7 Instrumentación para capturar el próximo crash

El diagnóstico llegó hasta acá porque el crash no dejó ni traceback de Python ni core dump. Ambas cosas se arreglan de antemano.

En la **primera celda** del notebook, junto a `setup_multiprocessing()`:

```python
import faulthandler
faulthandler.enable(file=open("/tmp/yolo_fault.log", "w"), all_threads=True)
```

`all_threads=True` es la parte que importa: vuelca el stack de Python de **todos** los hilos en el momento del fault, que es exactamente lo que decide si el culpable es el hilo principal o uno de los `pt_data_pin`.

Y para tener un core dump con backtrace nativo, antes de lanzar VS Code / Jupyter:

```bash
ulimit -c unlimited
```

### C.8 Resumen

| | |
| --- | --- |
| **Síntoma** | `general protection fault` en `libtorch_python.so`, kernel de Jupyter muerto sin traceback |
| **Dónde** | `c10::intrusive_ptr<c10::TensorImpl, c10::UndefinedTensorImpl>::reset_()` `+0x46` — llamada al destructor virtual con un puntero a vtable no canónico |
| **Qué es** | Use-after-free de un `Tensor`: el bloque de heap del `TensorImpl` ya había sido reutilizado |
| **Cuándo** | Batch 262 de 262 — al agotarse el iterador de la época, cuando `_reset()` libera hasta 16 batches prefetcheados de golpe |
| **Causa** | Ciclo de vida de tensores en `/dev/shm` entre 16 workers persistentes, 2 hilos `pt_data_pin` y el allocator host de XPU; agravado por `non_blocking=True` sobre un buffer pinneado sin referencias vivas |
| **No es** | OOM, cuelgue de GPU, ni una regresión de [6.1](#61-crash-no-determinista-general-protection-fault--segfault-at-0-tras-1h-de-entrenamiento) — `forkserver` sigue funcionando bien |
| **Fix propuesto** | `pin_memory=False` + quitar `non_blocking=True` (costo medido: <0.1%), y bajar los workers del `val_loader` |
