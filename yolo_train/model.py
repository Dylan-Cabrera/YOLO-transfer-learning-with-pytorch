"""Construccion del modelo de deteccion (YOLO11) y carga de pesos.

El modelo se instancia como un ``nn.Module`` estandar de PyTorch
(``DetectionModel`` de Ultralytics), sin pasar por el ``Trainer`` de alto
nivel de la libreria. Esto da control total sobre el loop de entrenamiento,
a costa de tener que reimplementar manualmente algunas piezas (ver
`engine.py` y `metrics.py`).
"""
import argparse

import torch
from ultralytics.nn.tasks import DetectionModel
from ultralytics.cfg import get_cfg


def build_model(
    weights: str,
    nc: int,
    device: torch.device,
    args: argparse.Namespace,
) -> DetectionModel:
    """Instancia la arquitectura YOLO11 y, si corresponde, transfiere pesos preentrenados.

    Soporta dos modos segun la extension de ``weights``:
        - ``.pt``: checkpoint entrenado (ej. sobre COCO). Se cargan los pesos
          compatibles por shape y se descartan los que no matchean (
          tipicamente la cabeza de deteccion, si ``nc`` difiere del dataset
          original).
        - cualquier otro valor (ej. ``"yolo11s"`` o ``"yolo11s.yaml"``): se
          interpreta como configuracion de arquitectura y el modelo se
          inicializa con pesos aleatorios.

    Args:
        weights: Ruta a un checkpoint ``.pt`` o nombre/ruta de config
            ``.yaml`` de la arquitectura.
        nc: Numero de clases del dataset objetivo (puede diferir del ``nc``
            con el que se entreno originalmente el checkpoint).
        device: Device donde se debe mover el modelo.
        args: Namespace con los hiperparametros de la loss
            (``box_gain``, ``cls_gain``, ``dfl_gain``), tipicamente el
            resultado de ``config.parse_args``.

            Nota de diseno: en el notebook original esta funcion leia
            ``args.box_gain`` etc. sin recibir ``args`` como parametro,
            porque en una notebook todas las celdas comparten el mismo
            namespace global. Al modularizar en archivos separados eso deja
            de funcionar, asi que aca se pasa `args` explicitamente.

    Returns:
        Instancia de ``DetectionModel`` en modo train, ya en el device
        indicado, con ``model.args`` y ``model.criterion`` configurados
        (necesarios para poder llamar a ``model.criterion(preds, batch)``
        durante el entrenamiento).
    """
    if weights.endswith(".pt"):
        # yolo11s.pt es un checkpoint oficial de Ultralytics (fuente confiable),
        # asi que es seguro cargarlo con weights_only=False. PyTorch >=2.6 cambio
        # el default a weights_only=True por seguridad (evita ejecutar codigo
        # arbitrario embebido en pickles no confiables), lo cual rompe la carga
        # de checkpoints que incluyen clases completas como DetectionModel.
        ckpt = torch.load(weights, map_location="cpu", weights_only=False)
        cfg = ckpt["model"].yaml if hasattr(ckpt.get("model"), "yaml") else "yolo11s.yaml"
        model = DetectionModel(cfg=cfg, ch=3, nc=nc)
        state_dict = ckpt["model"].float().state_dict()

        # Filtrar claves cuyo shape no coincide (tipicamente la cabeza de
        # deteccion model.23.cv3.*, porque el checkpoint tiene nc=80 (COCO)
        # y nuestro modelo tiene nc=8). strict=False solo ignora claves
        # faltantes/sobrantes, NO mismatches de shape, por eso hay que
        # sacarlas a mano antes de cargar.
        model_state = model.state_dict()
        compatible_state = {}
        skipped = []
        for k, v in state_dict.items():
            if k in model_state and model_state[k].shape == v.shape:
                compatible_state[k] = v
            else:
                skipped.append(k)

        model.load_state_dict(compatible_state, strict=False)
        print(f"Pesos cargados desde {weights} ({len(compatible_state)} tensores transferidos, "
              f"{len(skipped)} omitidos por mismatch de shape, ej: nc=80 -> nc={nc})")
    else:
        # e.g. "yolo11s.yaml" o directamente el nombre "yolo11s" -> "yolo11s.yaml"
        cfg = weights if weights.endswith(".yaml") else f"{weights}.yaml"
        model = DetectionModel(cfg=cfg, ch=3, nc=nc)

    model.to(device)
    model.train()

    # DetectionModel.criterion (la loss de deteccion de Ultralytics) necesita
    # un objeto de config con, entre otras cosas, los pesos box/cls/dfl.
    overrides = {"box": args.box_gain, "cls": args.cls_gain, "dfl": args.dfl_gain}
    model.args = get_cfg(overrides=overrides)
    model.criterion = model.init_criterion()
    return model
