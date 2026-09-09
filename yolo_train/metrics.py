"""Calculo de metricas de validacion (mAP) para el modelo de deteccion.

Ultralytics resuelve esto internamente en su propio Validator; como aca no
usamos esa clase, se reimplementa el flujo minimo necesario:
prediccion -> NMS -> formateo a boxes/scores/labels -> `torchmetrics`.

Dos detalles que no son obvios y que estaban rompiendo las metricas:

1. **`max_detection_thresholds` y el backend de mAP.** Con el backend por
   defecto (``pycocotools``), pedir umbrales distintos de los de COCO
   (``[1, 10, 100]``) hace que ``map`` salga ``-1.0`` mientras ``map_50``
   sigue dando bien: pycocotools busca la fila ``maxDets=100`` en su tabla de
   resultados y, si no existe, devuelve el valor centinela ``-1``. Por eso se
   usa el backend ``faster_coco_eval``, que respeta los umbrales pedidos (y de
   paso es mas rapido).

2. **El NMS corre en CPU, no en la XPU.** En esta GPU integrada el NMS es
   patologicamente lento. Medido con predicciones reales de este modelo
   (batch de 16, 9261 anchors, mismos parametros):

   =========  ==============  =====================
   device     seg. por batch  proyectado a 1152 img
   =========  ==============  =====================
   xpu                 12.54                  903 s
   cpu                  0.21                   15 s
   =========  ==============  =====================

   Unas 60 veces mas rapido en CPU, con resultados identicos. Como la metrica
   tambien vive en CPU, mover ahi las predicciones no cuesta nada extra: de
   todos modos tenian que viajar.

   Esto ademas arreglaba un problema de correctitud, no solo de velocidad:
   ``non_max_suppression`` de Ultralytics corta por tiempo
   (``2.0 + max_time_img * batch`` segundos) y, cuando lo excede, hace
   ``break`` del bucle de imagenes, o sea **las imagenes que faltaban del batch
   se devuelven sin ninguna deteccion**. Corriendo en la XPU se excedia el
   limite en casi todos los batches (de ahi el spam de "NMS time limit
   exceeded"), asi que la mayoria de las imagenes entraba al mAP como si el
   modelo no hubiera predicho nada: por eso el mAP@50 saltaba de forma erratica
   entre epocas. Se deja ademas un limite de tiempo holgado como red de
   seguridad, para que nunca vuelva a truncar en silencio.
"""
from typing import Optional, Tuple

import torch
from ultralytics.utils.ops import xywh2xyxy
from ultralytics.utils.nms import non_max_suppression
from torchmetrics.detection.mean_ap import MeanAveragePrecision

from .device_utils import loss_items_to_tensor, move_batch_to_device

#: Umbrales de detecciones maximas por imagen. El tercer valor (300) es el que
#: usa Ultralytics como `max_det`; con el backend correcto, `map` lo respeta.
MAX_DETECTION_THRESHOLDS = [1, 10, 300]

#: Device donde corre el NMS. CPU a proposito: ver punto 2 del docstring.
NMS_DEVICE = "cpu"

#: Segundos por imagen que se le permiten al NMS antes de cortar. El default de
#: Ultralytics (0.05) da 2.8s por batch de 16. Corriendo en CPU el NMS tarda
#: ~0.2s por batch, asi que este valor no es el punto de operacion sino una red
#: de seguridad: existe para que un caso patologico falle ruidosamente (aviso
#: en consola) en vez de devolver imagenes vacias sin que nadie se entere.
NMS_MAX_TIME_IMG = 5.0


def build_map_metric(device: Optional[torch.device] = None) -> MeanAveragePrecision:
    """Crea el objeto de metrica de mAP (formato COCO bbox).

    La metrica vive en **CPU** a proposito: el calculo real de mAP corre en
    numpy dentro del backend de COCO, asi que tenerla en la XPU solo agrega
    miles de allocaciones chicas en el allocator del device y transferencias de
    ida y vuelta, sin ganar nada.

    Args:
        device: Device donde acumular. Por defecto CPU, que es lo recomendado.
            Se mantiene el parametro para poder forzar otro device si hiciera
            falta.

    Returns:
        Instancia de ``MeanAveragePrecision`` lista para usarse con
        ``.update()`` / ``.compute()`` / ``.reset()``.
    """
    metric = MeanAveragePrecision(
        iou_type="bbox",
        max_detection_thresholds=MAX_DETECTION_THRESHOLDS,
        backend="faster_coco_eval",  # ver punto 1 del docstring del modulo
    )
    return metric.to(device) if device is not None else metric


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    val_loader: torch.utils.data.DataLoader,
    map_metric: MeanAveragePrecision,
    nc: int,
    device: torch.device,
    device_type: str,
    conf_thres: float = 0.001,
    iou_thres: float = 0.6,
    max_det: int = 300,
) -> Tuple[torch.Tensor, float, float]:
    """Corre una epoca completa de validacion: loss + mAP@50 y mAP@50-95.

    Flujo por cada batch:
        1. Forward pass e inferencia de la loss de validacion (misma loss
           que en train, para poder comparar train vs val).
        2. Non-Maximum Suppression (NMS) sobre las predicciones crudas.
        3. Conversion de predicciones y ground truth al formato de
           diccionarios ``{"boxes", "scores", "labels"}`` que espera
           ``torchmetrics``, ya en CPU.
        4. Acumulacion en la metrica de mAP (no se calcula hasta el final).

    Args:
        model: Modelo en modo eval, con ``model.criterion`` ya configurado
            (ver `model.build_model`).
        val_loader: DataLoader del split de validacion.
        map_metric: Metrica de mAP, tipicamente creada con
            `build_map_metric`. Se resetea al inicio de esta funcion.
        nc: Numero de clases del dataset (requerido por NMS).
        device: Device donde estan el modelo y los datos.
        device_type: ``"xpu"`` o ``"cpu"``, usado para habilitar/deshabilitar
            autocast (mixed precision).
        conf_thres: Umbral de confianza del NMS. 0.001 es el valor de COCO y el
            que usa Ultralytics; subirlo acelera mucho la validacion a costa de
            un mAP levemente menor.
        iou_thres: Umbral de IoU del NMS.
        max_det: Detecciones maximas por imagen que se conservan.

    Returns:
        Tupla ``(val_loss, map_50, map_50_95)``:
            - ``val_loss``: tensor de shape ``(3,)`` con el promedio de
              [box_loss, cls_loss, dfl_loss] sobre todo el split.
            - ``map_50``: mAP con IoU threshold 0.5 (float).
            - ``map_50_95``: mAP promediado sobre IoU thresholds 0.5:0.95
              (la metrica principal, equivalente al "mAP" de COCO).
    """
    model.eval()
    map_metric.reset()  # limpiar acumulados de la epoca anterior
    val_loss = torch.zeros(3, device=device)
    metric_device = map_metric.device

    imgs_totales = 0
    imgs_sin_detecciones = 0

    for batch in val_loader:
        batch = move_batch_to_device(batch, device)

        # 1. Inferencia + loss de validacion
        with torch.autocast(device_type=device_type, enabled=(device_type == "xpu")):
            preds = model(batch["img"])
            _, loss_items = model.criterion(preds, batch)

            val_loss += loss_items_to_tensor(loss_items, device)

        # 2. Non-Maximum Suppression (NMS): de miles de anchors a N detecciones
        #    finales. Corre en CPU (~60x mas rapido que en la XPU) y con un
        #    limite de tiempo holgado para que nunca trunque el batch. Ver
        #    punto 2 del docstring del modulo.
        preds_raw = preds[0] if isinstance(preds, tuple) else preds
        preds_nms = non_max_suppression(
            # Se transfiere primero y se convierte despues: bajo autocast el
            # tensor viene en media precision, asi viaja la mitad de los bytes.
            preds_raw.detach().to(NMS_DEVICE).float(),
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            nc=nc,
            max_det=max_det,
            max_time_img=NMS_MAX_TIME_IMG,
        )

        # 3. Formatear predicciones y ground truth para torchmetrics. Todo se
        #    pasa al device de la metrica (CPU) antes de acumular.
        preds_list = []
        targets_list = []
        img_h, img_w = batch["img"].shape[2:]

        for i in range(len(batch["img"])):
            # -- Predicciones de la imagen i --
            p = preds_nms[i]  # formato: [N, 6] -> x1, y1, x2, y2, conf, cls
            imgs_totales += 1
            if len(p) == 0:
                imgs_sin_detecciones += 1
                preds_list.append({
                    "boxes": torch.empty((0, 4), device=metric_device),
                    "scores": torch.empty((0,), device=metric_device),
                    "labels": torch.empty((0,), dtype=torch.long, device=metric_device),
                })
            else:
                p = p.to(metric_device, dtype=torch.float32)
                preds_list.append({"boxes": p[:, :4], "scores": p[:, 4], "labels": p[:, 5].long()})

            # -- Ground truth de la imagen i (viene en formato xywh normalizado) --
            idx = batch["batch_idx"] == i
            cls_gt = batch["cls"][idx].view(-1).long().to(metric_device)
            bboxes_gt = batch["bboxes"][idx].clone()

            if len(bboxes_gt) > 0:
                bboxes_gt = xywh2xyxy(bboxes_gt)
                bboxes_gt[:, [0, 2]] *= img_w
                bboxes_gt[:, [1, 3]] *= img_h
                bboxes_gt = bboxes_gt.to(metric_device, dtype=torch.float32)
            else:
                bboxes_gt = torch.empty((0, 4), device=metric_device)

            targets_list.append({"boxes": bboxes_gt, "labels": cls_gt})

        # 4. Acumular resultados del batch (el calculo real se hace en compute())
        map_metric.update(preds_list, targets_list)

    # --- Metricas finales de la epoca ---
    metrics_result = map_metric.compute()
    map_50 = metrics_result["map_50"].item()
    map_50_95 = metrics_result["map"].item()

    # Un mAP de -1 no es "el modelo predice mal": es el centinela de "no se pudo
    # calcular". Si aparece, las metricas de esta epoca no sirven para comparar
    # ni para el early stopping, asi que conviene que se vea.
    if map_50_95 < 0:
        print(
            "  ADVERTENCIA: mAP@50-95 = -1 (no se pudo calcular). Suele ser el "
            "backend de la metrica ignorando max_detection_thresholds; revisar "
            "build_map_metric()."
        )
    if imgs_sin_detecciones == imgs_totales and imgs_totales:
        print(
            f"  ADVERTENCIA: ninguna de las {imgs_totales} imagenes de validacion "
            "produjo detecciones; el mAP no es informativo."
        )

    val_loss /= max(len(val_loader), 1)
    return val_loss, map_50, map_50_95
