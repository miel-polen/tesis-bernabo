"""
Detección y recorte de los granos de polen en las fotografías de los portaobjetos.

Antes de binarizar se corrige la iluminación (flat-field); sin esa corrección
se pierden los granos de las zonas más oscuras del campo.
"""
import cv2
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple

from . import config


@dataclass
class GrainData:
    """Medidas y recortes de un grano."""
    original_file: str
    subfolder: str
    grain_id: int
    contour_area_px: float
    diameter_px: float
    diameter_um: float
    bbox_x: int
    bbox_y: int
    bbox_width: int
    bbox_height: int
    touches_border: bool
    laplacian_variance: float
    solidity: float
    image_raw: np.ndarray
    image_color_norm: np.ndarray
    image_debug: Optional[np.ndarray] = None  # recorte con el contorno en verde (sólo con --debug)


def load_image(image_path: Path) -> np.ndarray:
    """Lee la imagen en BGR."""
    img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"No se pudo leer la imagen: {image_path}")
    return img


def normalize_illumination(image: np.ndarray) -> np.ndarray:
    """Corrige la iluminación despareja dividiendo por el fondo (flat-field).

    El fondo se estima con un desenfoque gaussiano de núcleo muy grande. Cada
    píxel se divide por ese fondo y se reescala a la media original. Se hace
    por canal, así que también se corrige el balance de color.
    """
    img_f = image.astype(np.float32)
    ks = config.BG_BLUR_KERNEL_SIZE
    background = cv2.GaussianBlur(img_f, (ks, ks), 0)
    mean_val = background.mean()
    corrected = img_f / (background + 1e-6) * mean_val
    return np.clip(corrected, 0, 255).astype(np.uint8)


def apply_color_normalization(image: np.ndarray, method: str) -> np.ndarray:
    """Normalización de color por canal.

    mean_std: (valor - media) / desvío, reescalado a 0-255.
    percentile: recorta entre los percentiles 2 y 98 y reescala a 0-255.
    """
    img_f = image.astype(np.float32)
    out = np.zeros_like(img_f)
    for c in range(3):
        ch = img_f[:, :, c]
        if method == "mean_std":
            mean, std = ch.mean(), ch.std()
            if std < 1e-6:
                std = 1e-6
            norm = (ch - mean) / std
            # ±2 desvíos quedan dentro de 0-255
            out[:, :, c] = np.clip(norm * 64 + 128, 0, 255)
        elif method == "percentile":
            lo, hi = np.percentile(ch, [2, 98])
            if hi == lo:
                out[:, :, c] = 128
            else:
                out[:, :, c] = np.clip((ch - lo) / (hi - lo) * 255, 0, 255)
        else:
            out[:, :, c] = ch
    return out.astype(np.uint8)


def mask_background(
    crop: np.ndarray,
    contour: np.ndarray,
    x1: int,
    y1: int,
) -> np.ndarray:
    """Pone en negro todo lo que queda fuera del contorno."""
    contour_local = contour - np.array([x1, y1])
    mask = np.zeros(crop.shape[:2], dtype=np.uint8)
    cv2.drawContours(mask, [contour_local], -1, 255, -1)
    result = crop.copy()
    result[mask == 0] = 0
    return result


def _apply_morphology(binary: np.ndarray) -> np.ndarray:
    """Cierre (2 iteraciones) y apertura (1) con un elemento elíptico."""
    ks = config.MORPH_KERNEL_SIZE
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ks, ks))
    out = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel, iterations=2)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel, iterations=1)
    return out


def _threshold_blurred(blurred: np.ndarray, invert: bool = True) -> np.ndarray:
    """Umbral de Otsu. Con invert=True el polen queda en blanco (BINARY_INV).

    Si Otsu deja casi toda la imagen de un mismo color (menos del 1 % o más del
    99 % en blanco), se usa un umbral adaptativo gaussiano.
    """
    flags = cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU if invert else cv2.THRESH_BINARY + cv2.THRESH_OTSU
    _, binary = cv2.threshold(blurred, 0, 255, flags)
    white_frac = np.sum(binary == 255) / binary.size
    if white_frac < 0.01 or white_frac > 0.99:
        block = 151
        inv_flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        binary = cv2.adaptiveThreshold(blurred, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, inv_flag, block, 2)
    return binary


def preprocess_for_detection(image: np.ndarray, invert: bool = True) -> np.ndarray:
    """Gris, CLAHE, desenfoque, umbral y morfología: devuelve la máscara binaria."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(
        clipLimit=config.CLAHE_CLIP_LIMIT,
        tileGridSize=config.CLAHE_TILE_SIZE,
    )
    gray = clahe.apply(gray)
    blurred = cv2.GaussianBlur(gray, (config.BLUR_KERNEL_SIZE, config.BLUR_KERNEL_SIZE), 0)
    binary = _threshold_blurred(blurred, invert=invert)
    return _apply_morphology(binary)


def calculate_circularity(contour: np.ndarray) -> float:
    """4π·área / perímetro² (1 es un círculo perfecto)."""
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if perimeter == 0:
        return 0
    circularity = 4 * np.pi * area / (perimeter ** 2)
    return circularity


def find_pollen_contours(binary_image: np.ndarray) -> List[np.ndarray]:
    """Contornos externos que pasan los cuatro filtros: área, circularidad,
    solidez y extent."""
    contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    valid_contours = []
    for contour in contours:
        area = cv2.contourArea(contour)

        if area < config.MIN_CONTOUR_AREA or area > config.MAX_CONTOUR_AREA:
            continue

        circularity = calculate_circularity(contour)
        if circularity < config.MIN_CIRCULARITY:
            continue

        solidity = _compute_solidity(contour)
        if solidity < config.MIN_SOLIDITY:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        bbox_area = w * h
        extent = area / bbox_area if bbox_area > 0 else 0
        if extent < config.MIN_EXTENT:
            continue

        valid_contours.append(contour)

    return valid_contours


def extract_grain_image(
    original_image: np.ndarray,
    contour: np.ndarray
) -> Tuple[np.ndarray, Tuple[int, int, int, int], int, int]:
    """Recorta el grano con un margen alrededor.

    Devuelve (recorte, bbox, x1, y1), con bbox=(x, y, w, h) y (x1, y1) el
    origen del recorte dentro de la imagen.
    """
    x, y, w, h = cv2.boundingRect(contour)

    pad_x = int(w * config.EXTRACTION_PADDING)
    pad_y = int(h * config.EXTRACTION_PADDING)

    img_h, img_w = original_image.shape[:2]
    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    extracted = original_image[y1:y2, x1:x2].copy()

    return extracted, (x, y, w, h), x1, y1


def resize_to_output_size(image: np.ndarray, background_color: Optional[Tuple[int, int, int]] = None) -> np.ndarray:
    """Lleva el recorte a OUTPUT_SIZE sin deformarlo, centrado sobre un fondo liso."""
    target_w, target_h = config.OUTPUT_SIZE
    h, w = image.shape[:2]

    scale = min(target_w / w, target_h / h)
    new_w = int(w * scale)
    new_h = int(h * scale)

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    if background_color is None:
        bg_bgr = config.BACKGROUND_COLOR[::-1]  # RGB a BGR
    else:
        bg_bgr = tuple(background_color)
    output = np.full((target_h, target_w, 3), bg_bgr, dtype=np.uint8)

    x_offset = (target_w - new_w) // 2
    y_offset = (target_h - new_h) // 2
    output[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return output


def _compute_laplacian_variance(image: np.ndarray) -> float:
    """Varianza del laplaciano, como medida de nitidez."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F, ksize=3)
    return float(np.var(lap))


def _compute_solidity(contour: np.ndarray) -> float:
    """Área del contorno / área de su envolvente convexa."""
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    if hull_area < 1e-6:
        return 0.0
    return float(area / hull_area)


def segment_image(image_path: Path) -> Tuple[List[GrainData], np.ndarray]:
    """Segmenta una fotografía y devuelve sus granos.

    Devuelve (granos, imagen corregida). La imagen corregida es la que se usa
    para los recortes y para la imagen anotada.
    """
    original = load_image(image_path)
    corrected = normalize_illumination(original)
    img_h, img_w = corrected.shape[:2]

    if config.DUAL_POLARITY:
        binary_inv = preprocess_for_detection(corrected, invert=True)
        binary_norm = preprocess_for_detection(corrected, invert=False)
        contours_inv = find_pollen_contours(binary_inv)
        contours_norm = find_pollen_contours(binary_norm)
        contours = contours_inv if len(contours_inv) >= len(contours_norm) else contours_norm
    else:
        binary = preprocess_for_detection(corrected, invert=True)
        contours = find_pollen_contours(binary)

    grains = []
    for idx, contour in enumerate(contours, start=1):
        extracted, bbox, x1, y1 = extract_grain_image(corrected, contour)
        x, y, w, h = bbox

        touches_border = (
            x <= 0 or y <= 0 or x + w >= img_w or y + h >= img_h
        )
        solidity = _compute_solidity(contour)

        # El área se mide sobre la foto original, antes de reescalar el
        # recorte; de acá sale el metadato de tamaño del clasificador.
        contour_area = cv2.contourArea(contour)
        diameter_px = 2 * np.sqrt(contour_area / np.pi)
        diameter_um = diameter_px * config.UM_PER_PIXEL

        # Variante raw (la que usa el clasificador): fondo negro fuera del contorno
        masked_raw = mask_background(extracted, contour, x1, y1)
        image_raw = resize_to_output_size(masked_raw, background_color=(0, 0, 0))

        image_debug = None
        if config.DEBUG_DATASET:
            image_debug = masked_raw.copy()
            contour_local = contour - np.array([x1, y1])
            cv2.drawContours(image_debug, [contour_local], -1, (0, 255, 0), 2)
            image_debug = resize_to_output_size(image_debug, background_color=(0, 0, 0))

        # Variante con color normalizado (no se usó en la tesis)
        color_norm = apply_color_normalization(extracted, config.COLOR_NORM_METHOD)
        masked_cnorm = mask_background(color_norm, contour, x1, y1)
        image_color_norm = resize_to_output_size(masked_cnorm, background_color=(0, 0, 0))

        laplacian_variance = _compute_laplacian_variance(image_raw)

        grain = GrainData(
            original_file=image_path.name,
            subfolder=image_path.parent.name,
            grain_id=idx,
            contour_area_px=contour_area,
            diameter_px=diameter_px,
            diameter_um=diameter_um,
            bbox_x=bbox[0],
            bbox_y=bbox[1],
            bbox_width=bbox[2],
            bbox_height=bbox[3],
            touches_border=touches_border,
            laplacian_variance=laplacian_variance,
            solidity=solidity,
            image_raw=image_raw,
            image_color_norm=image_color_norm,
            image_debug=image_debug,
        )
        grains.append(grain)

    return grains, corrected


def save_grain_pair(grain: GrainData, output_root: Path) -> Tuple[Path, Path]:
    """Guarda las dos variantes del recorte (y la de depuración, si corresponde).

    Estructura: crops_raw/{foto}/..., crops_color_normalized/{foto}/... y, con
    --debug, debug/{foto}/...

    Devuelve (ruta_raw, ruta_color_norm).
    """
    stem = Path(grain.original_file).stem
    filename = f"{stem}_grain_{grain.grain_id:03d}.{config.OUTPUT_FORMAT}"

    raw_dir = config.CROPS_RAW_DIR / stem
    cnorm_dir = config.CROPS_COLOR_NORM_DIR / stem
    raw_dir.mkdir(parents=True, exist_ok=True)
    cnorm_dir.mkdir(parents=True, exist_ok=True)

    path_raw = raw_dir / filename
    path_cnorm = cnorm_dir / filename
    cv2.imwrite(str(path_raw), grain.image_raw)
    cv2.imwrite(str(path_cnorm), grain.image_color_norm)

    if config.DEBUG_DATASET and grain.image_debug is not None:
        debug_dir = config.DEBUG_DIR / stem
        debug_dir.mkdir(parents=True, exist_ok=True)
        path_debug = debug_dir / filename
        cv2.imwrite(str(path_debug), grain.image_debug)

    return path_raw, path_cnorm


def create_annotated_image(original_image: np.ndarray, grains: List[GrainData]) -> np.ndarray:
    """Copia de la foto (ya corregida) con un rectángulo y el número de cada grano."""
    annotated = original_image.copy()

    for grain in grains:
        x, y = grain.bbox_x, grain.bbox_y
        w, h = grain.bbox_width, grain.bbox_height
        cv2.rectangle(
            annotated,
            (x, y),
            (x + w, y + h),
            config.ANNOTATION_COLOR,
            config.ANNOTATION_THICKNESS
        )

        text = str(grain.grain_id)
        font = cv2.FONT_HERSHEY_SIMPLEX

        text_size = cv2.getTextSize(text, font, config.ANNOTATION_FONT_SCALE, 2)[0]
        text_x = x
        text_y = y - 5

        # si no entra arriba del rectángulo, va abajo
        if text_y < text_size[1]:
            text_y = y + h + text_size[1] + 5

        cv2.putText(
            annotated,
            text,
            (text_x, text_y),
            font,
            config.ANNOTATION_FONT_SCALE,
            config.ANNOTATION_FONT_COLOR,
            2
        )

    return annotated
