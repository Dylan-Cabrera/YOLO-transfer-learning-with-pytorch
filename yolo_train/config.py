"""Configuracion y parseo de argumentos de entrenamiento.

Este modulo centraliza todos los hiperparametros e hiperopciones del
entrenamiento en un unico punto de entrada (`parse_args`), para que el resto
del paquete no tenga que preocuparse por de donde vienen los valores (CLI,
notebook, valores por defecto).
"""
import argparse
from typing import List, Optional

from .runtime import DEFAULT_START_METHOD

#: Nombre por defecto del dataset, usado para construir la ruta a data.yaml
#: cuando no se especifica --data explicitamente.
DEFAULT_DATASET = "./proyecto/dataset/epp_taller"


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Define y parsea los argumentos de linea de comandos del entrenamiento.

    Args:
        argv: Lista de strings a parsear (ej. ``["--epochs", "10"]``). Si es
            ``None``, se toman los argumentos reales de la linea de comandos
            (``sys.argv``). Pasar una lista vacia ``[]`` es la forma
            recomendada de usar esta funcion desde un notebook, para obtener
            los valores por defecto sin depender de sys.argv.

    Returns:
        argparse.Namespace con todos los hiperparametros de entrenamiento
        (data, weights, epochs, imgsz, batch, workers, lr0, device, project,
        name, log_interval, resume, start_method, conf_thres, box_gain,
        cls_gain, dfl_gain).
    """
    p = argparse.ArgumentParser(description="Entrenamiento de YOLO11 sobre PyTorch (CPU/XPU).")

    # --- Datos y pesos ---
    p.add_argument("--data", type=str, default=f"{DEFAULT_DATASET}/data.yaml",
                    help="Ruta al archivo data.yaml del dataset (formato Ultralytics).")
    p.add_argument("--weights", type=str, default="yolo11s.pt",
                    help="Pesos preentrenados (.pt) o arquitectura (.yaml) desde donde arrancar.")

    # --- Hiperparametros de entrenamiento ---
    p.add_argument("--epochs", type=int, default=50, help="Numero maximo de epocas.")
    p.add_argument("--imgsz", type=int, default=640, help="Tamano de imagen de entrada (pixeles).")
    p.add_argument("--batch", type=int, default=16, help="Tamano de batch.")
    p.add_argument("--workers", type=int, default=0, help="Workers del DataLoader.")
    p.add_argument("--lr0", type=float, default=0.01, help="Learning rate inicial (post-warmup).")

    # --- Entorno de ejecucion ---
    p.add_argument("--device", type=str, default="xpu",
                    help="Device deseado ('xpu', 'cuda', 'cpu'). Cae a CPU si no esta disponible.")
    p.add_argument("--project", type=str, default="runs_vanilla",
                    help="Carpeta raiz donde se guardan checkpoints y logs de TensorBoard.")
    p.add_argument("--name", type=str, default="train",
                    help="Subcarpeta del run dentro de --project.")
    p.add_argument("--log-interval", type=int, default=20,
                    help="Cada cuantos batches se imprime/loguea el progreso.")
    p.add_argument("--resume", action="store_true",
                    help="Reanudar desde el last.pt del run (--project/--name) en vez de "
                         "empezar de cero.")
    p.add_argument("--start-method", dest="start_method", type=str,
                    default=DEFAULT_START_METHOD, choices=["forkserver", "spawn", "fork"],
                    help="Como se crean los procesos worker del DataLoader. 'forkserver' "
                         "(default) evita que hereden el contexto de la XPU, que es lo que "
                         "hacia crashear el entrenamiento; 'fork' reproduce ese bug.")

    # --- Validacion ---
    p.add_argument("--conf-thres", dest="conf_thres", type=float, default=0.001,
                    help="Umbral de confianza del NMS en validacion. 0.001 es el valor de "
                         "COCO/Ultralytics; subirlo (ej. 0.01) acelera bastante la "
                         "validacion a costa de un mAP levemente menor.")

    # --- Pesos de las distintas componentes de la loss (ver ultralytics DetectionLoss) ---
    p.add_argument("--box-gain", dest="box_gain", type=float, default=7.5,
                    help="Peso de la loss de bounding box (default Ultralytics: 7.5).")
    p.add_argument("--cls-gain", dest="cls_gain", type=float, default=0.5,
                    help="Peso de la loss de clasificacion (default Ultralytics: 0.5).")
    p.add_argument("--dfl-gain", dest="dfl_gain", type=float, default=1.5,
                    help="Peso de la loss DFL (default Ultralytics: 1.5).")

    return p.parse_args(argv)
