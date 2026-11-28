"""Optimizador, planificador de la tasa de aprendizaje y mixup.

Las variantes (tasa distinta para el extractor, coseno con calentamiento,
congelar el extractor las primeras épocas, mixup o cutmix) se activan desde
Config. Por defecto se usa la receta de la tesis: ReduceLROnPlateau sobre la
pérdida de validación, una sola tasa, sin congelar y sin mixup.
"""

import math

import numpy as np
import torch
import torch.optim as optim


def split_backbone_head_params(model):
    """Devuelve (parámetros del extractor, parámetros de la cabeza). El extractor
    es model.backbone; la cabeza es el resto (meta_mlp y classifier)."""
    backbone_ids = set()
    backbone_params, head_params = [], []
    if hasattr(model, "backbone"):
        for p in model.backbone.parameters():
            backbone_ids.add(id(p))
    for p in model.parameters():
        (backbone_params if id(p) in backbone_ids else head_params).append(p)
    return backbone_params, head_params


def set_backbone_requires_grad(model, requires_grad):
    if hasattr(model, "backbone"):
        for p in model.backbone.parameters():
            p.requires_grad = requires_grad


def build_optimizer(model, config):
    """Adam, con la opción de una tasa distinta para el extractor.

    Con BACKBONE_LR_MULT == 1.0 (por defecto) es un Adam común sobre todos los
    parámetros.
    """
    lr = config.LEARNING_RATE
    wd = config.WEIGHT_DECAY
    mult = getattr(config, "BACKBONE_LR_MULT", 1.0)
    if mult == 1.0:
        return optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    backbone_params, head_params = split_backbone_head_params(model)
    return optim.Adam(
        [
            {"params": backbone_params, "lr": lr * mult},
            {"params": head_params, "lr": lr},
        ],
        lr=lr, weight_decay=wd,
    )


def build_scheduler(optimizer, config, num_epochs):
    """Devuelve (planificador, step_mode).

    step_mode es "val_loss" para ReduceLROnPlateau (scheduler.step(val_loss)) o
    "epoch" para el coseno con calentamiento (scheduler.step() en cada época).
    """
    sched_name = getattr(config, "SCHEDULER", "plateau")
    if sched_name == "cosine_warmup":
        warmup = max(0, int(getattr(config, "WARMUP_EPOCHS", 0)))

        def lr_lambda(epoch):
            if warmup > 0 and epoch < warmup:
                return float(epoch + 1) / float(warmup)
            progress = (epoch - warmup) / max(1, num_epochs - warmup)
            return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

        return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda), "epoch"

    # Por defecto: ReduceLROnPlateau sobre la pérdida de validación
    return optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=3
    ), "val_loss"


def _rand_bbox(h, w, lam, rng):
    """Rectángulo al azar para CutMix que cubre (1-lam) del área."""
    cut_rat = math.sqrt(1.0 - lam)
    cw, ch = int(w * cut_rat), int(h * cut_rat)
    cx, cy = rng.integers(0, w), rng.integers(0, h)
    x1, x2 = np.clip(cx - cw // 2, 0, w), np.clip(cx + cw // 2, 0, w)
    y1, y2 = np.clip(cy - ch // 2, 0, h), np.clip(cy + ch // 2, 0, h)
    return int(x1), int(y1), int(x2), int(y2)


def mixup_batch(images, sizes, labels, alpha, mode="mixup", rng=None):
    """Aplica mixup o cutmix. Devuelve (imágenes, tamaños, y_a, y_b, lam)."""
    rng = rng or np.random.default_rng()
    lam = float(rng.beta(alpha, alpha)) if alpha > 0 else 1.0
    perm = torch.randperm(images.size(0), device=images.device)
    y_a, y_b = labels, labels[perm]

    if mode == "cutmix":
        h, w = images.size(2), images.size(3)
        x1, y1, x2, y2 = _rand_bbox(h, w, lam, rng)
        images = images.clone()
        images[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1) / (h * w))
    else:
        images = lam * images + (1.0 - lam) * images[perm]

    mixed_sizes = lam * sizes + (1.0 - lam) * sizes[perm] if sizes is not None else sizes
    return images, mixed_sizes, y_a, y_b, lam


def mixup_loss(criterion, outputs, y_a, y_b, lam):
    return lam * criterion(outputs, y_a) + (1.0 - lam) * criterion(outputs, y_b)
