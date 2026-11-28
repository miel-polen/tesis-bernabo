"""Normalizaciones de color para las entradas RGB.

El color de cada vidrio depende de la tinción y de la iluminación, y eso no se
traslada a vidrios nuevos. Estas transformaciones permiten probar si
normalizar el color mejora a los modelos RGB.

Reciben y devuelven una imagen PIL RGB y van al principio de la cadena de
transformaciones. Por defecto no se aplica ninguna.

Opciones de get_color_norm_transform:
  - None o "none": ninguna (la de la tesis)
  - "reinhard": media y desvío en LAB iguales a los de una referencia
  - "per_image_std": estandarización de cada canal dentro de la imagen
  - "clahe": CLAHE sobre el canal L
  - "gray_world": balance de blancos de mundo gris
"""

import numpy as np
from PIL import Image

try:
    import cv2
except Exception:  # pragma: no cover
    cv2 = None

# Media y desvío de referencia en LAB para Reinhard. Son valores neutros; se
# pueden calcular sobre un vidrio de referencia y pasarlos a ReinhardNormalize.
DEFAULT_LAB_MEAN = (148.0, 128.0, 128.0)
DEFAULT_LAB_STD = (40.0, 12.0, 12.0)


def _pil_to_bgr(img):
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _bgr_to_pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


class ReinhardNormalize:
    """Lleva la media y el desvío de cada canal LAB a los de la referencia."""

    def __init__(self, target_mean=DEFAULT_LAB_MEAN, target_std=DEFAULT_LAB_STD):
        self.target_mean = np.asarray(target_mean, dtype=np.float32)
        self.target_std = np.asarray(target_std, dtype=np.float32)

    def __call__(self, img):
        if cv2 is None:
            return img
        bgr = _pil_to_bgr(img)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        mean = lab.reshape(-1, 3).mean(axis=0)
        std = lab.reshape(-1, 3).std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        lab = (lab - mean) / std * self.target_std + self.target_mean
        lab = np.clip(lab, 0, 255).astype(np.uint8)
        bgr_out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        return _bgr_to_pil(bgr_out)


class PerImageStandardize:
    """Estandariza cada canal dentro de la imagen y vuelve a [0, 255]."""

    def __call__(self, img):
        arr = np.array(img.convert("RGB"), dtype=np.float32)
        mean = arr.reshape(-1, 3).mean(axis=0)
        std = arr.reshape(-1, 3).std(axis=0)
        std = np.where(std < 1e-6, 1.0, std)
        arr = (arr - mean) / std
        # ganancia fija para volver al rango de una imagen
        arr = np.clip(arr * 64.0 + 128.0, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


class CLAHENormalize:
    """Ecualización adaptativa de histograma (CLAHE) sobre el canal L."""

    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def __call__(self, img):
        if cv2 is None:
            return img
        bgr = _pil_to_bgr(img)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=self.clip_limit, tileGridSize=self.tile_grid_size)
        l = clahe.apply(l)
        lab = cv2.merge((l, a, b))
        return _bgr_to_pil(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))


class GrayWorldWhiteBalance:
    """Balance de blancos de mundo gris: cada canal se lleva a la media común."""

    def __call__(self, img):
        arr = np.array(img.convert("RGB"), dtype=np.float32)
        means = arr.reshape(-1, 3).mean(axis=0)
        gray = means.mean()
        gains = np.where(means < 1e-6, 1.0, gray / means)
        arr = np.clip(arr * gains, 0, 255).astype(np.uint8)
        return Image.fromarray(arr)


_FACTORY = {
    "none": lambda: None,
    "reinhard": ReinhardNormalize,
    "per_image_std": PerImageStandardize,
    "clahe": CLAHENormalize,
    "gray_world": GrayWorldWhiteBalance,
}


def get_color_norm_transform(name):
    """Transformación PIL -> PIL para `name`; None si es "none"."""
    if name is None:
        return None
    key = str(name).strip().lower()
    if key in ("none", ""):
        return None
    if key not in _FACTORY:
        raise ValueError(f"color_norm desconocida: '{name}'. Opciones: {sorted(_FACTORY)}")
    return _FACTORY[key]()


def available_color_norms():
    return sorted(_FACTORY)
