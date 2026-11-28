"""
Segmenta todas las fotografías de una carpeta y guarda los recortes de cada
grano y el archivo metadata.csv con sus medidas.

Uso:
    python -m segmentacion.main --input-dir RUTA --output-dir RUTA [--workers N] ...

``python -m segmentacion.main --help`` muestra todas las opciones.
"""
import csv
import cv2
import logging
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

from . import config
from .segmentation import (
    GrainData,
    create_annotated_image,
    save_grain_pair,
    segment_image,
)

logger = logging.getLogger(__name__)


def get_input_images() -> List[Path]:
    """Todas las imágenes .tif y .tiff de INPUT_DIR, buscando en subcarpetas.

    Se juntan en un conjunto para no procesar dos veces la misma ruta.
    """
    images: set[Path] = set()
    for f in config.INPUT_DIR.rglob("*.tif"):
        images.add(f)
    for f in config.INPUT_DIR.rglob("*.tiff"):
        images.add(f)
    return sorted(images)


def _subfolder_name(image_path: Path) -> str:
    """Nombre de la carpeta que contiene la imagen (INPUT_DIR si está suelta)."""
    if image_path.parent == config.INPUT_DIR:
        return config.INPUT_DIR.name
    return image_path.parent.name


def ensure_output_dirs(source_stems: set) -> None:
    """Crea annotated/, crops_raw/{foto}, crops_color_normalized/{foto} y,
    con --debug, debug/{foto}."""
    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    config.ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
    config.CROPS_RAW_DIR.mkdir(parents=True, exist_ok=True)
    config.CROPS_COLOR_NORM_DIR.mkdir(parents=True, exist_ok=True)
    if config.DEBUG_DATASET:
        config.DEBUG_DIR.mkdir(parents=True, exist_ok=True)
        for stem in source_stems:
            (config.DEBUG_DIR / stem).mkdir(exist_ok=True)
    for stem in source_stems:
        (config.CROPS_RAW_DIR / stem).mkdir(exist_ok=True)
        (config.CROPS_COLOR_NORM_DIR / stem).mkdir(exist_ok=True)


def write_metadata_csv(grains: List[Dict]) -> Path:
    """Escribe metadata.csv con las medidas de cada grano."""
    csv_path = config.OUTPUT_DIR / "metadata.csv"

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "original_file",
            "subfolder",
            "grain_id",
            "contour_area_px",
            "diameter_px",
            "diameter_um",
            "bbox_x",
            "bbox_y",
            "bbox_width",
            "bbox_height",
            "touches_border",
            "laplacian_variance",
            "solidity",
        ])

        for g in grains:
            writer.writerow([
                g["original_file"],
                g["subfolder"],
                g["grain_id"],
                f"{g['contour_area_px']:.2f}",
                f"{g['diameter_px']:.2f}",
                f"{g['diameter_um']:.2f}",
                g["bbox_x"],
                g["bbox_y"],
                g["bbox_width"],
                g["bbox_height"],
                g["touches_border"],
                f"{g['laplacian_variance']:.4f}",
                f"{g['solidity']:.4f}",
            ])

    return csv_path


def _grain_to_dict(grain: GrainData) -> Dict:
    """Pasa un GrainData a diccionario, sin las imágenes."""
    return {
        "original_file": grain.original_file,
        "subfolder": grain.subfolder,
        "grain_id": grain.grain_id,
        "contour_area_px": grain.contour_area_px,
        "diameter_px": grain.diameter_px,
        "diameter_um": grain.diameter_um,
        "bbox_x": grain.bbox_x,
        "bbox_y": grain.bbox_y,
        "bbox_width": grain.bbox_width,
        "bbox_height": grain.bbox_height,
        "touches_border": 1 if grain.touches_border else 0,
        "laplacian_variance": grain.laplacian_variance,
        "solidity": grain.solidity,
    }


def process_single_image(
    img_path: Path,
) -> Tuple[List[Dict], int]:
    """Segmenta una foto, guarda sus recortes y la imagen anotada.

    Se puede llamar en secuencia o desde un proceso del pool.
    Devuelve (lista de granos como diccionarios, cantidad de granos).
    """
    subfolder = _subfolder_name(img_path)

    grains, corrected = segment_image(img_path)

    for grain in grains:
        save_grain_pair(grain, config.OUTPUT_DIR)

    if grains:
        annotated = create_annotated_image(corrected, grains)
        annotated_filename = (
            f"{subfolder}_{img_path.stem}_annotated.{config.OUTPUT_FORMAT}"
        )
        annotated_path = config.ANNOTATED_DIR / annotated_filename
        config.ANNOTATED_DIR.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(annotated_path), annotated)

    return [_grain_to_dict(g) for g in grains], len(grains)


def main():
    config.parse_args()

    config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    log_format = "%(asctime)s [%(levelname)s] %(message)s"
    log_datefmt = "%H:%M:%S"
    log_file = config.OUTPUT_DIR / f"segmentation_run_{config.RUN_TIMESTAMP}.log"

    logging.basicConfig(
        level=logging.INFO,
        format=log_format,
        datefmt=log_datefmt,
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(str(log_file), mode="w"),
        ],
    )

    logger.info("=" * 60)
    logger.info("Segmentación de granos de polen")
    logger.info("=" * 60)
    logger.info("Entrada          : %s", config.INPUT_DIR)
    logger.info("Salida           : %s", config.OUTPUT_DIR)
    logger.info("Tamaño recorte   : %s", config.OUTPUT_SIZE)
    logger.info("Escala           : %.4f um/px", config.UM_PER_PIXEL)
    logger.info("Núcleo de fondo  : %d", config.BG_BLUR_KERNEL_SIZE)
    logger.info("Norm. de color   : %s", config.COLOR_NORM_METHOD)
    logger.info("Depuración       : %s", config.DEBUG_DATASET)
    logger.info("Solidez mínima   : %.2f", config.MIN_SOLIDITY)
    logger.info("Extent mínimo    : %.2f", config.MIN_EXTENT)
    if getattr(config, "RELAX_FILTERS", False):
        logger.info("Filtros relajados: sí")
    logger.info("Doble polaridad  : %s", config.DUAL_POLARITY)
    logger.info("Procesos         : %d", config.WORKERS)
    logger.info("Log              : %s", log_file)

    images = get_input_images()
    logger.info("%d imágenes para procesar", len(images))

    if not images:
        logger.warning("No se encontraron imágenes.")
        return

    source_stems = {img.stem for img in images}
    ensure_output_dirs(source_stems)

    all_grain_dicts: List[Dict] = []
    failed: List[Tuple[Path, str]] = []

    if config.WORKERS > 1:
        with ProcessPoolExecutor(max_workers=config.WORKERS) as pool:
            future_to_path = {
                pool.submit(process_single_image, p): p for p in images
            }
            for future in as_completed(future_to_path):
                img_path = future_to_path[future]
                try:
                    grain_dicts, count = future.result()
                    logger.info("%s  =>  %d granos", img_path.name, count)
                    all_grain_dicts.extend(grain_dicts)
                except Exception as exc:
                    logger.error("ERROR en %s: %s", img_path.name, exc)
                    failed.append((img_path, str(exc)))
    else:
        for img_path in images:
            try:
                grain_dicts, count = process_single_image(img_path)
                logger.info("%s  =>  %d granos", img_path.name, count)
                all_grain_dicts.extend(grain_dicts)
            except Exception as exc:
                logger.error("ERROR en %s: %s", img_path.name, exc)
                failed.append((img_path, str(exc)))

    csv_path = write_metadata_csv(all_grain_dicts)

    logger.info("=" * 60)
    logger.info("RESUMEN")
    logger.info("=" * 60)
    logger.info("Granos extraídos: %d", len(all_grain_dicts))
    logger.info("Metadatos en: %s", csv_path)

    if failed:
        logger.warning("%d imagen(es) con error:", len(failed))
        for path, reason in failed:
            logger.warning("  %s: %s", path.name, reason)

    logger.info("Listo.")


if __name__ == "__main__":
    main()
