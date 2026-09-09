"""Guardado y carga de checkpoints del modelo.

Un checkpoint incluye modelo, optimizador y la metrica de mAP con la que se
guardo, para poder reanudar entrenamiento o simplemente recargar el mejor
modelo al final del training.
"""
from pathlib import Path
from typing import Optional, Tuple

import torch

from .device_utils import de_parallel


def save_checkpoint(
    path: Path,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    map_50_95: float,
    best_map: Optional[float] = None,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> dict:
    """Guarda un checkpoint de entrenamiento en disco.

    Args:
        path: Ruta destino del archivo ``.pt`` (ej. ``save_dir / "last.pt"``).
        epoch: Numero de epoca (0-indexed) en la que se guarda.
        model: Modelo a guardar. Se "des-paraleliza" antes de extraer el
            ``state_dict`` (ver `device_utils.de_parallel`).
        optimizer: Optimizador cuyo estado tambien se persiste, para poder
            reanudar el entrenamiento sin perder momentum/estadisticas.
        map_50_95: Metrica de mAP@50-95 asociada a este checkpoint.
        best_map: Mejor mAP visto hasta esta epoca. Se guarda para que un
            entrenamiento reanudado no "olvide" cual era el record y vuelva a
            pisar ``best.pt`` con un modelo peor.
        scaler: ``GradScaler`` de mixed precision, si se usa. Su escala se
            adapta durante el entrenamiento, asi que reanudar sin ella
            reintroduce los primeros pasos de calibracion.

    Returns:
        El diccionario del checkpoint que se acaba de guardar (por si el
        llamador quiere inspeccionarlo sin releerlo de disco).
    """
    ckpt = {
        "epoch": epoch,
        "model": de_parallel(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "map": map_50_95,
        "best_map": best_map if best_map is not None else map_50_95,
    }
    if scaler is not None:
        ckpt["scaler"] = scaler.state_dict()
    torch.save(ckpt, path)
    return ckpt


def load_checkpoint_for_resume(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler] = None,
) -> Tuple[int, float]:
    """Restaura un entrenamiento interrumpido desde ``last.pt``.

    Args:
        path: Ruta al checkpoint a reanudar (tipicamente ``save_dir/"last.pt"``).
        model: Modelo sobre el que se cargan los pesos, in-place.
        optimizer: Optimizador sobre el que se carga el estado, in-place.
        device: Device donde mapear los tensores al cargarlos.
        scaler: ``GradScaler`` a restaurar, si el checkpoint lo incluye.

    Returns:
        Tupla ``(start_epoch, best_map)``: la epoca por la que continuar y el
        mejor mAP conocido. Si el checkpoint no existe, devuelve
        ``(0, float("-inf"))`` para arrancar de cero.
    """
    if not path.exists():
        print(f"No hay checkpoint en {path}; se arranca desde la epoca 0.")
        return 0, float("-inf")

    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    if scaler is not None and "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])

    start_epoch = int(ckpt.get("epoch", -1)) + 1
    best_map = float(ckpt.get("best_map", ckpt.get("map", float("-inf"))))
    print(
        f"Entrenamiento reanudado desde {path}: se continua en la epoca "
        f"{start_epoch + 1} (mejor mAP@50-95 previo = {best_map:.4f})."
    )
    return start_epoch, best_map


def load_best_checkpoint(
    path: Path,
    model: torch.nn.Module,
    device: torch.device,
) -> Optional[dict]:
    """Carga en `model` los pesos del mejor checkpoint guardado, si existe.

    Pensada para llamarse al final del entrenamiento, para dejar `model`
    apuntando siempre a la mejor version vista (no necesariamente la
    ultima epoca corrida).

    Args:
        path: Ruta al checkpoint (ej. ``save_dir / "best.pt"``).
        model: Modelo sobre el que se cargan los pesos, in-place.
        device: Device donde mapear los tensores al cargarlos.

    Returns:
        El diccionario del checkpoint cargado, o ``None`` si ``path`` no
        existe (ej. si el entrenamiento se interrumpio antes de la primera
        epoca completa).
    """
    if not path.exists():
        return None
    best_ckpt = torch.load(path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model"])
    print(f"Pesos del mejor modelo (mAP@50-95={best_ckpt['map']:.4f}) recargados desde {path}")
    return best_ckpt
