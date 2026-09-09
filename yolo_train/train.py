"""Orquestacion completa del entrenamiento: dataloaders, modelo, loop de epocas.

Este es el modulo de mas alto nivel del paquete: conecta dataloaders,
modelo, optimizador, loop de entrenamiento (`engine.py`), validacion
(`metrics.py`) y checkpointing (`checkpoint.py`) en un unico flujo, epoca
por epoca, con early stopping.
"""
import argparse
import time
from pathlib import Path

import torch
from torch.utils.tensorboard import SummaryWriter

from .data import build_dataloader
from .model import build_model
from .optimizer import build_optimizer, cosine_lr
from .device_utils import get_device
from .engine import train_one_epoch
from .metrics import build_map_metric, validate
from .checkpoint import save_checkpoint, load_best_checkpoint, load_checkpoint_for_resume
from .runtime import DEFAULT_START_METHOD, setup_multiprocessing


# --- Configuracion de early stopping ---
# Se dejan como constantes de modulo (en vez de argumentos de CLI) porque no
# suelen variar entre runs; si en el futuro conviene ajustarlas por
# experimento, es facil moverlas a `config.parse_args`.
PATIENCE = 20          # epocas a esperar sin mejora antes de frenar
MIN_DELTA = 1e-4       # mejora minima en mAP@50-95 para considerar progreso real


def train(args: argparse.Namespace) -> None:
    """Ejecuta el entrenamiento completo segun los hiperparametros de `args`.

    Flujo de alto nivel:
        0. Configura el arranque de procesos de los workers **antes** de
           inicializar la XPU (ver `runtime.setup_multiprocessing`).
        1. Resuelve el device y arma los dataloaders de train/val.
        2. Construye modelo, optimizador, scaler de mixed precision y
           TensorBoard writer; si ``args.resume``, restaura el estado del
           ultimo checkpoint.
        3. Por cada epoca: entrena, valida (loss + mAP), loguea, guarda
           checkpoints (``last.pt`` siempre, ``best.pt`` si mejora) y
           evalua early stopping.
        4. Al terminar (por agotar epocas o por early stopping), recarga los
           pesos del mejor checkpoint en `model` antes de retornar.

    Args:
        args: Namespace con todos los hiperparametros, tipicamente el
            resultado de ``config.parse_args()``. Debe incluir al menos:
            ``data``, ``imgsz``, ``batch``, ``workers``, ``weights``,
            ``device``, ``lr0``, ``epochs``, ``project``, ``name``,
            ``log_interval``, ``box_gain``, ``cls_gain``, ``dfl_gain``.
            Opcionalmente ``resume``, ``start_method`` y ``conf_thres``.

    Returns:
        None. Como efecto secundario, se guardan checkpoints en
        ``{args.project}/{args.name}/`` y logs de TensorBoard en
        ``{args.project}/{args.name}/logs``.
    """
    # PRIMERO de todo, antes de tocar la XPU: deja configurado un metodo de
    # arranque de procesos que no clone el contexto de la GPU a los workers
    # (ver runtime.py). Si esto corre despues de inicializar la XPU pierde
    # efecto y avisa.
    start_method = setup_multiprocessing(getattr(args, "start_method", DEFAULT_START_METHOD))

    device = get_device(args.device)
    print(f"Usando device: {device} | workers={args.workers} ({start_method})")

    train_loader, data_dict = build_dataloader(
        args.data, args.imgsz, args.batch, split="train", workers=args.workers, augment=True
    )
    val_loader, _ = build_dataloader(
        args.data, args.imgsz, args.batch, split="val", workers=args.workers, augment=False
    )

    nc = data_dict["nc"]
    model = build_model(args.weights, nc, device, args)

    momentum_target = getattr(args, "momentum", 0.937)
    optimizer = build_optimizer(model, lr0=args.lr0, momentum=momentum_target)

    device_type = device.type  # "xpu" o "cpu"
    scaler = torch.amp.GradScaler(device_type, enabled=(device_type == "xpu"))

    save_dir = Path(args.project) / args.name
    save_dir.mkdir(parents=True, exist_ok=True)

    writer = SummaryWriter(log_dir=str(save_dir / "logs"))

    # Estado de early stopping. `best_map` arranca en -inf, no en 0.0: con 0.0,
    # una primera epoca con mAP valido pero bajo (o negativo, si la metrica
    # falla) nunca supera el umbral y `best.pt` no se llega a escribir nunca.
    patience_counter = 0
    best_map = float("-inf")
    start_epoch = 0

    if getattr(args, "resume", False):
        start_epoch, best_map = load_checkpoint_for_resume(
            save_dir / "last.pt", model, optimizer, device, scaler
        )

    # Warmup: primeras ~3 epocas de iteraciones (ver engine.train_one_epoch)
    warmup_iters = 3 * len(train_loader)

    # La metrica se crea una sola vez y se resetea al inicio de cada
    # validacion (ver metrics.validate), para no pagar el costo de
    # reinstanciarla en cada epoca. Vive en CPU a proposito (ver
    # metrics.build_map_metric).
    map_metric = build_map_metric()

    for epoch in range(start_epoch, args.epochs):
        # Escala de LR por cosine annealing (se aplica solo fuera del warmup)
        lr_scale = cosine_lr(epoch, args.epochs, args.lr0)
        t0 = time.time()

        train_one_epoch(
            model, train_loader, optimizer, scaler, device, device_type,
            epoch, args.epochs, args.lr0, momentum_target, warmup_iters,
            args.log_interval, lr_scale, writer, save_dir,
        )

        # --- Validacion con mAP ---
        val_loss, map_50, map_50_95 = validate(
            model, val_loader, map_metric, nc, device, device_type,
            conf_thres=getattr(args, "conf_thres", 0.001),
        )
        total_val_loss = val_loss.sum().item()

        writer.add_scalar("Val/total_loss", total_val_loss, epoch)
        writer.add_scalar("Val/box_loss", val_loss[0].item(), epoch)
        writer.add_scalar("Metrics/mAP_50", map_50, epoch)
        writer.add_scalar("Metrics/mAP_50_95", map_50_95, epoch)

        dt = time.time() - t0
        print(f"[Epoch {epoch+1}] Loss: {total_val_loss:.4f} | mAP@50: {map_50:.4f} | mAP@50-95: {map_50_95:.4f} | {dt:.1f}s")

        # --- Checkpoint y early stopping ---
        save_checkpoint(
            save_dir / "last.pt", epoch, model, optimizer, map_50_95,
            best_map=best_map, scaler=scaler,
        )

        if map_50_95 < 0:
            # mAP = -1 significa "no se pudo calcular" (ver metrics.validate).
            # Contarlo como "sin mejora" haria saltar el early stopping por un
            # problema de instrumentacion y no por falta de progreso real.
            print("  -> mAP invalido; no cuenta para best.pt ni para early stopping.")
        elif map_50_95 > best_map + MIN_DELTA:
            best_map = map_50_95
            save_checkpoint(
                save_dir / "best.pt", epoch, model, optimizer, map_50_95,
                best_map=best_map, scaler=scaler,
            )
            print(f"  -> Nuevo mejor modelo guardado (mAP@50-95={best_map:.4f})")
            patience_counter = 0
        else:
            patience_counter += 1
            print(f"  -> Sin mejora significativa ({patience_counter}/{PATIENCE})")
            if patience_counter >= PATIENCE:
                print(f"Early stopping activado. Sin mejoras en mAP durante {PATIENCE} epocas.")
                break

    # Recargar los mejores pesos al terminar, para que `model` quede
    # apuntando a la mejor version vista (no necesariamente la ultima epoca).
    load_best_checkpoint(save_dir / "best.pt", model, device)

    print(f"Entrenamiento terminado. Checkpoints en: {save_dir}")
    writer.close()
