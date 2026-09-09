"""Loop de entrenamiento de una epoca.

Contiene la logica de "un paso de entrenamiento": warmup de LR/momentum,
forward + backward con mixed precision, gradient clipping y logging a
TensorBoard. Deliberadamente no incluye validacion ni checkpointing (eso
vive en `metrics.py` y `checkpoint.py` respectivamente) para que esta
funcion se pueda testear/leer de forma aislada.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from .device_utils import loss_items_to_tensor, move_batch_to_device


def train_one_epoch(
    model: torch.nn.Module,
    train_loader: torch.utils.data.DataLoader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.GradScaler,
    device: torch.device,
    device_type: str,
    epoch: int,
    epochs: int,
    lr0: float,
    momentum_target: float,
    warmup_iters: int,
    log_interval: int,
    lr_scale: float,
    writer: SummaryWriter,
    save_dir: Path,
) -> None:
    """Entrena el modelo durante una epoca completa sobre `train_loader`.

    Por cada batch:
        1. Ajusta LR y momentum (warmup lineal al inicio del entrenamiento,
           luego cosine annealing).
        2. Forward + loss bajo autocast (mixed precision en XPU).
        3. Si la loss no es finita (NaN/Inf), se descarta el batch entero
           **sin hacer backward ni step**, para no propagar la corrupcion a
           los pesos ni al momentum del optimizador. Tras
           ``max_nan_streak`` batches seguidos asi, se restauran los pesos del
           ultimo checkpoint y se baja el LR a la mitad de forma permanente.
        4. Backward escalado (``GradScaler``), unscale, gradient clipping y
           optimizer step.
        5. Cada ``log_interval`` batches, loguea a TensorBoard y por consola
           el promedio movil de las 3 componentes de la loss (box/cls/dfl).

    Args:
        model: Modelo en modo train.
        train_loader: DataLoader del split de entrenamiento.
        optimizer: Optimizador (ver `optimizer.build_optimizer`).
        scaler: ``GradScaler`` para mixed precision.
        device: Device donde estan modelo y datos.
        device_type: ``"xpu"`` o ``"cpu"``, controla si autocast/GradScaler
            estan habilitados.
        epoch: Epoca actual (0-indexed), solo para logging/prints.
        epochs: Total de epocas planificadas, solo para logging/prints.
        lr0: Learning rate base (post-warmup, antes del cosine annealing).
        momentum_target: Momentum objetivo una vez terminado el warmup.
        warmup_iters: Cantidad de iteraciones (batches) de warmup lineal de
            LR y momentum, tipicamente ``3 * len(train_loader)``.
        log_interval: Cada cuantos batches se emite un log.
        lr_scale: Factor de cosine annealing para esta epoca (ver
            `optimizer.cosine_lr`), aplicado fuera del periodo de warmup.
        writer: ``SummaryWriter`` de TensorBoard donde se loguean las
            metricas de entrenamiento.
        save_dir: Directorio donde `checkpoint.save_checkpoint` guarda
            ``last.pt``, usado para restaurar pesos si la loss da NaN
            varias veces seguidas.

    Returns:
        None. Los efectos son: el modelo queda actualizado (in-place) y se
        escriben logs a ``writer`` / stdout.
    """
    model.train()
    running_loss = torch.zeros(3, device=device)  # box, cls, dfl

    nan_streak = 0
    max_nan_streak = 3

    # Factor persistente de castigo al LR. Cada vez que la loss diverge se
    # reduce a la mitad y se mantiene asi. Tiene que vivir fuera del schedule
    # porque el warmup/cosine reescribe `pg["lr"]` en cada iteracion: castigar
    # el LR modificando `pg["lr"]` directamente no tiene ningun efecto, se
    # pisa en el batch siguiente.
    lr_damping = 1.0

    for i, batch in enumerate(train_loader):
        global_iter = epoch * len(train_loader) + i

        # --- Warmup de LR y momentum ---
        # Durante las primeras `warmup_iters` iteraciones, LR y momentum
        # suben linealmente desde valores conservadores hasta sus targets.
        # Esto evita "shocks" de gradiente al principio del entrenamiento,
        # cuando los pesos (sobre todo la cabeza de deteccion, reinicializada
        # por el cambio de nc) todavia no estan calibrados.
        if global_iter < warmup_iters:
            xi = [0, warmup_iters]
            for pg in optimizer.param_groups:
                pg["lr"] = np.interp(global_iter, xi, [0.0, lr0]) * lr_damping
                pg["momentum"] = np.interp(global_iter, xi, [0.8, momentum_target])
        else:
            for pg in optimizer.param_groups:
                pg["lr"] = lr0 * lr_scale * lr_damping
                pg["momentum"] = momentum_target

        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type=device_type, enabled=(device_type == "xpu")):
            preds = model(batch["img"])
            loss, loss_items = model.criterion(preds, batch)

        # --- Guarda contra divergencia ---
        # El chequeo va ANTES del backward: si la loss ya es NaN/Inf, hacer
        # backward y step con ella propaga la corrupcion a los pesos y al
        # estado del optimizador (el momentum queda NaN y no se recupera solo).
        # Descartar el batch solo sirve si se descarta entero.
        if not torch.isfinite(loss).all():
            nan_streak += 1
            if nan_streak >= max_nan_streak:
                last_ckpt_path = save_dir / "last.pt"
                if last_ckpt_path.exists():
                    ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
                    model.load_state_dict(ckpt["model"])
                    optimizer.load_state_dict(ckpt["optimizer"])
                    lr_damping *= 0.5
                    print(
                        f"  Loss no finita {max_nan_streak} veces seguidas: pesos "
                        f"restaurados desde {last_ckpt_path} y LR reducido a "
                        f"{lr_damping:.3f}x."
                    )
                else:
                    print(
                        f"Loss NaN {max_nan_streak} veces seguidas pero no hay "
                        f"checkpoint en {last_ckpt_path} todavia; se continua sin restaurar."
                    )
                nan_streak = 0
            continue

        nan_streak = 0

        # Reducir la perdida a un escalar antes del backward
        scaler.scale(loss.mean()).backward()

        # Unscale antes de clip: clip_grad_norm_ debe operar sobre
        # gradientes reales, no escalados por el GradScaler
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)

        scaler.step(optimizer)
        scaler.update()

        running_loss += loss_items_to_tensor(loss_items, device)

        if i % log_interval == 0:
            avg = running_loss / (i + 1)
            global_step = epoch * len(train_loader) + i

            writer.add_scalar("Train/box_loss", avg[0], global_step)
            writer.add_scalar("Train/cls_loss", avg[1], global_step)
            writer.add_scalar("Train/dfl_loss", avg[2], global_step)
            writer.add_scalar("Train/learning_rate", optimizer.param_groups[0]["lr"], global_step)

            print(
                f"Epoch {epoch+1}/{epochs} | Batch {i+1}/{len(train_loader)} "
                f"| box={avg[0]:.4f} cls={avg[1]:.4f} dfl={avg[2]:.4f} "
                f"| lr={optimizer.param_groups[0]['lr']:.5f}"
            )
