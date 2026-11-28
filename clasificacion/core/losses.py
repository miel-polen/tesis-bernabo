"""Funciones de pérdida y pesos por clase.

build_criterion devuelve la pérdida que indica Config.LOSS_TYPE ("ce",
"weighted_ce" o "focal"), con pesos inversos a la frecuencia de cada clase si
se piden. Por defecto es entropía cruzada con suavizado de etiquetas, la que
se usó en la tesis.
"""

from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_class_counts(dataset, num_classes):
    """Cantidad de imágenes de cada clase en un conjunto o en un Subset.

    Sirve para los conjuntos de data_loader, que guardan self.samples como
    (ruta, clase[, vidrio]). Devuelve una lista de largo num_classes.
    """
    from torch.utils.data import Subset

    if isinstance(dataset, Subset):
        base = dataset.dataset
        indices = list(dataset.indices)
        labels = [base.samples[i][1] for i in indices]
    else:
        labels = [s[1] for s in getattr(dataset, "samples", [])]

    counts = Counter(int(l) for l in labels)
    return [int(counts.get(c, 0)) for c in range(num_classes)]


def compute_class_weights(dataset, num_classes, device=None):
    """Pesos inversos a la frecuencia de cada clase, con media 1.

    Una clase sin imágenes recibe peso 0. Se escalan para que la media sobre
    las clases no vacías sea 1 y la pérdida quede en la misma escala que sin
    pesos.
    """
    counts = compute_class_counts(dataset, num_classes)
    weights = []
    for c in counts:
        weights.append(0.0 if c == 0 else 1.0 / c)

    nonzero = [w for w in weights if w > 0]
    if nonzero:
        mean_w = sum(nonzero) / len(nonzero)
        weights = [w / mean_w if w > 0 else 0.0 for w in weights]

    tensor = torch.tensor(weights, dtype=torch.float32)
    if device is not None:
        tensor = tensor.to(device)
    return tensor


class FocalLoss(nn.Module):
    """Pérdida focal multiclase (Lin et al., 2017).

    FL = -alpha_t * (1 - p_t)^gamma * log(p_t), con pesos por clase (alpha) y
    suavizado de etiquetas opcionales. Con gamma == 0 es la entropía cruzada.
    """

    def __init__(self, gamma=2.0, weight=None, label_smoothing=0.0, reduction="mean"):
        super().__init__()
        self.gamma = float(gamma)
        self.weight = weight
        self.label_smoothing = float(label_smoothing)
        self.reduction = reduction

    def forward(self, logits, target):
        ce = F.cross_entropy(
            logits,
            target,
            weight=self.weight,
            label_smoothing=self.label_smoothing,
            reduction="none",
        )
        # p_t: probabilidad de la clase verdadera
        pt = torch.exp(-ce) if self.label_smoothing == 0.0 else None
        if pt is None:
            log_probs = F.log_softmax(logits, dim=1)
            pt = torch.exp(log_probs.gather(1, target.unsqueeze(1)).squeeze(1))
        focal = ((1.0 - pt) ** self.gamma) * ce

        if self.reduction == "mean":
            return focal.mean()
        if self.reduction == "sum":
            return focal.sum()
        return focal


def build_criterion(config, train_dataset=None, num_classes=None, device=None,
                    label_smoothing=None):
    """Pérdida según config.LOSS_TYPE.

    - "ce": entropía cruzada con suavizado de etiquetas (sin pesos salvo que
      config.CLASS_WEIGHTING sea True).
    - "weighted_ce": entropía cruzada con pesos inversos a la frecuencia.
    - "focal": pérdida focal con gamma = config.FOCAL_GAMMA.

    Si se pasa label_smoothing, reemplaza a config.LABEL_SMOOTHING.
    """
    loss_type = getattr(config, "LOSS_TYPE", "ce")
    if label_smoothing is None:
        label_smoothing = getattr(config, "LABEL_SMOOTHING", 0.0)
    class_weighting = getattr(config, "CLASS_WEIGHTING", False)

    weight = None
    needs_weight = loss_type == "weighted_ce" or class_weighting
    if needs_weight:
        if train_dataset is None or num_classes is None:
            raise ValueError(
                "Para pesar las clases hacen falta train_dataset y num_classes."
            )
        weight = compute_class_weights(train_dataset, num_classes, device=device)

    if loss_type == "focal":
        return FocalLoss(
            gamma=getattr(config, "FOCAL_GAMMA", 2.0),
            weight=weight,
            label_smoothing=label_smoothing,
        )

    # "ce" y "weighted_ce" son la misma pérdida; cambian sólo los pesos
    return nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)
