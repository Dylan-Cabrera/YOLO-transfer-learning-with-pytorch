"""Utilidades relacionadas con el dispositivo de computo (CPU/XPU) y los batches.

Agrupa las funciones pequenas y transversales que se usan tanto en el loop de
entrenamiento (`engine.py`) como en el de validacion (`metrics.py`), para
evitar duplicarlas.
"""
import torch


def get_device(device_arg: str) -> torch.device:
    """Resuelve el device efectivo a partir de la preferencia del usuario.

    Actualmente solo verifica disponibilidad de XPU (Intel). Si se pide XPU
    pero no esta disponible en el entorno actual, cae automaticamente a CPU
    en vez de fallar.

    Args:
        device_arg: Device solicitado, tipicamente "xpu" o "cpu" (viene de
            ``args.device`` en `config.py`).

    Returns:
        torch.device efectivo a usar durante el entrenamiento.
    """
    return torch.device(device_arg if torch.xpu.is_available() else "cpu")


def de_parallel(model: torch.nn.Module) -> torch.nn.Module:
    """Devuelve el modelo "pelado" de cualquier wrapper de paralelismo.

    Si el modelo esta envuelto en ``DataParallel`` o
    ``DistributedDataParallel`` (entrenamiento multi-GPU), estos wrappers
    guardan el modelo real en el atributo ``.module``. En un setup
    single-device (como un unico XPU) el modelo no esta envuelto y se
    devuelve tal cual.

    Se define localmente en vez de importarla desde Ultralytics porque su
    ubicacion dentro de ``ultralytics.utils.*`` cambia entre versiones del
    paquete.

    Args:
        model: Modelo de PyTorch, envuelto o no en un wrapper de paralelismo.

    Returns:
        El ``nn.Module`` real, sin el wrapper de paralelismo.
    """
    return model.module if hasattr(model, "module") else model


def loss_items_to_tensor(loss_items, device: torch.device) -> torch.Tensor:
    """Normaliza el segundo valor que devuelve la loss a un Tensor 1-D.

    ``model.criterion(...)`` de Ultralytics devuelve las componentes de la loss
    (box / cls / dfl) como tensor, pero segun la version puede devolverlas como
    diccionario. Esta funcion acepta ambas formas para que el resto del codigo
    no tenga que ramificar.

    Args:
        loss_items: Tensor 1-D, o diccionario de componentes (tensores o
            floats).
        device: Device donde debe quedar el tensor resultante.

    Returns:
        Tensor 1-D de float32 con las componentes de la loss, ya desconectado
        del grafo de autograd.
    """
    if isinstance(loss_items, dict):
        valores = [
            v.detach() if torch.is_tensor(v) else torch.as_tensor(v)
            for v in loss_items.values()
        ]
        return torch.stack(valores).to(device=device, dtype=torch.float32)
    return loss_items.detach().to(device=device, dtype=torch.float32)


def move_batch_to_device(batch, device):
    batch["img"] = batch["img"].to(device, non_blocking=True).float() / 255.0
    for k in ("cls", "bboxes", "batch_idx"):
        batch[k] = batch[k].to(device)

    w, h = batch["bboxes"][:, 2], batch["bboxes"][:, 3]
    valid = (w > 1e-4) & (h > 1e-4)
    if not valid.all():
        batch["bboxes"] = batch["bboxes"][valid]
        batch["cls"] = batch["cls"][valid]
        batch["batch_idx"] = batch["batch_idx"][valid]

    return batch
