"""Optimizacion: construccion del optimizador y politica de learning rate.

Implementa el esquema clasico de Ultralytics/YOLO: SGD con Nesterov,
weight decay aplicado solo a pesos convolucionales (no a bias ni a los
parametros de BatchNorm), y un schedule de LR tipo cosine annealing.
"""
import math

import torch


def build_optimizer(
    model: torch.nn.Module,
    lr0: float = 0.01,
    momentum: float = 0.937,
    weight_decay: float = 5e-4,
) -> torch.optim.Optimizer:
    """Construye un SGD con Nesterov, separando parametros en 3 grupos.

    Separar los parametros es importante para no regularizar de mas: aplicar
    weight decay a los bias o a los parametros de BatchNorm (escala/offset)
    suele perjudicar el entrenamiento sin aportar generalizacion real.

    Grupos:
        - ``g_bias``: todos los bias -> sin weight decay.
        - ``g_bnw``: pesos de BatchNorm (1D) -> sin weight decay.
        - ``g_w``: el resto de los pesos (convoluciones, lineales) -> con
          weight decay.

    Args:
        model: Modelo cuyos parametros se van a optimizar.
        lr0: Learning rate inicial.
        momentum: Momentum de SGD.
        weight_decay: Weight decay aplicado solo al grupo de pesos "normales".

    Returns:
        Instancia de ``torch.optim.SGD`` con los 3 param groups configurados.
    """
    g_bnw, g_w, g_bias = [], [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "bias" in n:
            g_bias.append(p)
        # Los parentesis no cambian el comportamiento (`and` ya ligaba mas
        # fuerte que `or`), solo dejan explicito que la condicion de 1-D aplica
        # al `.weight` y no al `"bn" in n`.
        elif "bn" in n or (n.endswith(".weight") and p.ndim == 1):
            g_bnw.append(p)
        else:
            g_w.append(p)

    optimizer = torch.optim.SGD(
        [
            {"params": g_bias, "weight_decay": 0.0},
            {"params": g_bnw, "weight_decay": 0.0},
            {"params": g_w, "weight_decay": weight_decay},
        ],
        lr=lr0,
        momentum=momentum,
        nesterov=True,
    )
    return optimizer


def cosine_lr(epoch: int, epochs: int, lr0: float, lrf: float = 0.01) -> float:
    """Calcula el factor multiplicativo de cosine annealing para el LR.

    El learning rate efectivo de la epoca se obtiene como
    ``lr0 * cosine_lr(epoch, epochs, lr0)``. El factor decae suavemente
    desde 1.0 (epoca 0) hasta ``lrf`` (ultima epoca), siguiendo media
    campana de coseno.

    Args:
        epoch: Epoca actual (0-indexed).
        epochs: Numero total de epocas planificadas.
        lr0: Learning rate inicial (no se usa directamente en el calculo,
            se mantiene por consistencia de firma con el resto del codigo).
        lrf: Fraccion final del LR relativa a ``lr0`` (ej. 0.01 = el LR
            termina en 1% del inicial).

    Returns:
        Factor multiplicativo en el rango aproximado [lrf, 1.0].
    """
    return ((1 - math.cos(epoch * math.pi / max(epochs - 1, 1))) / 2) * (lrf - 1) + 1
