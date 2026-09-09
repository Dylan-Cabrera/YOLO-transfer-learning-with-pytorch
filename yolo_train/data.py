"""Carga del dataset y construccion de DataLoaders (formato Ultralytics).

Envuelve las utilidades de `ultralytics.data` para producir un
``torch.utils.data.DataLoader`` estandar, desacoplado del resto del
framework de entrenamiento de Ultralytics (no usamos su Trainer).

Sobre los workers: ver el docstring de `runtime.py`. Resumen de lo que se
configura aca y por que:

- ``multiprocessing_context``: los workers se crean con ``forkserver``, no con
  ``fork``, para que no hereden el contexto de la XPU del proceso padre.
- ``persistent_workers``: los workers se crean una sola vez para todo el
  entrenamiento, no una vez por epoca. Con la configuracion vieja (train + val,
  8 workers cada uno, sin persistencia) se creaban y destruian 16 procesos por
  epoca; a la epoca 10 ya se habian hecho ~160 clonaciones del proceso.
- ``worker_init_fn``: apaga el multithreading de OpenCV dentro del worker (sus
  hilos no se llevan bien con los procesos del DataLoader) y siembra el RNG de
  cada worker de forma reproducible, como hace el DataLoader de Ultralytics.
"""
import random
from typing import Optional, Tuple

import numpy as np
import torch
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import check_det_dataset

from .runtime import DEFAULT_START_METHOD, current_start_method


def _worker_init(worker_id: int) -> None:
    """Inicializa cada proceso worker del DataLoader.

    Args:
        worker_id: Indice del worker, provisto por PyTorch.
    """
    # OpenCV levanta su propio pool de hilos por proceso; dentro de los workers
    # eso compite con el resto y es una fuente conocida de cuelgues. Ultralytics
    # hace lo mismo al importar su paquete (ultralytics/utils/__init__.py), pero
    # aca se repite explicitamente para no depender de ese efecto secundario.
    import cv2

    cv2.setNumThreads(0)

    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def build_dataloader(
    data_yaml: str,
    imgsz: int,
    batch: int,
    split: str = "train",
    workers: int = 8,
    augment: bool = True,
    persistent_workers: Optional[bool] = None,
    pin_memory: bool = True,
    prefetch_factor: int = 2,
) -> Tuple[torch.utils.data.DataLoader, dict]:
    """Construye un DataLoader de PyTorch a partir de un data.yaml de Ultralytics.

    Args:
        data_yaml: Ruta al archivo ``data.yaml`` que describe el dataset
            (rutas de train/val, numero de clases, nombres de clases, etc.).
        imgsz: Tamano (en pixeles) al que se redimensionan las imagenes.
        batch: Tamano de batch.
        split: Que split cargar, ``"train"`` o ``"val"``. Controla si se usa
            `rect` (batches rectangulares, tipico de validacion) y si se
            aplica data augmentation.
        workers: Cantidad de workers del DataLoader (procesos paralelos de
            carga de datos). ``0`` carga todo en el proceso principal, sin
            subprocesos: mas lento, pero util para descartar que un problema
            venga de los workers.
        augment: Si aplicar data augmentation. Tipicamente ``True`` para
            train y ``False`` para val. Tambien controla si se hace shuffle
            y si se descartan batches incompletos (``drop_last``).
        persistent_workers: Si mantener vivos los workers entre epocas. Por
            defecto (``None``) se activa siempre que ``workers > 0``, que es lo
            que evita re-clonar procesos en cada epoca.
        pin_memory: Si usar memoria "pinned" para acelerar la transferencia
            host -> device.
        prefetch_factor: Batches que precarga cada worker. Con 8 workers y
            batch 16 a 640x640, cada unidad de prefetch son ~1.5 GB de RAM, asi
            que conviene no subirlo sin mirar la memoria disponible.

    Returns:
        Tupla ``(loader, data_dict)`` donde:
            - ``loader`` es el ``torch.utils.data.DataLoader`` listo para
              iterar.
            - ``data_dict`` es el diccionario parseado del data.yaml (incluye
              ``nc`` = numero de clases, usado luego para construir el
              modelo).
    """
    data_dict = check_det_dataset(data_yaml)
    img_path = data_dict[split]

    dataset = YOLODataset(
        img_path=img_path,
        data=data_dict,
        imgsz=imgsz,
        augment=augment,
        batch_size=batch,
        rect=(split == "val"),  # batches rectangulares solo tienen sentido sin shuffle
        cache=False,
        task="detect",
    )

    loader_kwargs = {}
    if workers > 0:
        # Si nadie llamo a setup_multiprocessing() todavia, se asume el metodo
        # por defecto: es mejor que caer silenciosamente en `fork`.
        loader_kwargs["multiprocessing_context"] = current_start_method() or DEFAULT_START_METHOD
        loader_kwargs["persistent_workers"] = (
            persistent_workers if persistent_workers is not None else True
        )
        loader_kwargs["prefetch_factor"] = prefetch_factor
        loader_kwargs["worker_init_fn"] = _worker_init

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch,
        shuffle=augment,  # shuffle en train, no en val
        num_workers=workers,
        collate_fn=YOLODataset.collate_fn,
        pin_memory=pin_memory,
        drop_last=augment,  # evita batches parciales que distorsionan las stats de BatchNorm en train
        **loader_kwargs,
    )
    return loader, data_dict
