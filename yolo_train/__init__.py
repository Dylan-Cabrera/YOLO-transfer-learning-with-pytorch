"""Paquete de entrenamiento de YOLO11 sobre PyTorch (con soporte Intel XPU).

Modulos:
    runtime      -- multiprocessing seguro junto a la XPU (`setup_multiprocessing`)
    config       -- parseo de argumentos / hiperparametros (`parse_args`)
    device_utils -- resolucion de device y utilidades de batch/modelo
    data         -- construccion de DataLoaders (`build_dataloader`)
    model        -- construccion del modelo y carga de pesos (`build_model`)
    optimizer    -- optimizador y schedule de LR
    engine       -- loop de una epoca de entrenamiento (`train_one_epoch`)
    metrics      -- validacion y calculo de mAP (`validate`)
    checkpoint   -- guardado/carga de checkpoints
    train        -- orquestacion completa (`train(args)`)

El punto de entrada interactivo (para correr un entrenamiento) es el
notebook `main.ipynb`, ubicado junto a esta carpeta.
"""
# `setup_multiprocessing` NO se llama al importar el paquete a proposito.
# Importar `yolo_train` arrastra torch y ultralytics, pero ninguno de los dos
# carga el runtime de la XPU (eso pasa recien en el primer `torch.xpu.*`), asi
# que importar es seguro y el orden se puede decidir despues. Ademas, los
# workers del DataLoader importan `yolo_train.data` y pasarian por este
# archivo: levantar el servidor de procesos desde ahi es justo lo que no hay
# que hacer.
#
# Lo llama `train.train()` como primer paso, y conviene llamarlo explicito en
# la primera celda del notebook, siempre antes de tocar la XPU.
from .runtime import setup_multiprocessing
from .config import parse_args
from .train import train

__all__ = ["parse_args", "train", "setup_multiprocessing"]
