"""
Parámetros de la segmentación de granos de polen.

Los valores de este módulo son los que se usaron en la tesis. parse_args() fija
las rutas de entrada y salida y permite cambiar los umbrales desde la línea de
comandos.
"""
import argparse
from datetime import datetime
from pathlib import Path

# Rutas (las define parse_args, no tienen valor por defecto)
INPUT_DIR = None
OUTPUT_DIR = None
ANNOTATED_DIR = None
CROPS_RAW_DIR = None
CROPS_COLOR_NORM_DIR = None
DEBUG_DIR = None
RUN_TIMESTAMP = None

# Normalización de color de la variante crops_color_normalized
COLOR_NORM_METHOD = "mean_std"  # "mean_std" o "percentile"

# Opciones de depuración
DEBUG_DATASET = False  # guarda en debug/ los recortes con el contorno dibujado
RELAX_FILTERS = False  # --relax-filters
DUAL_POLARITY = False  # prueba BINARY y BINARY_INV y se queda con la mejor

# Escala: 227 px = 100 µm con el objetivo de 10x
PIXELS_PER_100_UM = 227
UM_PER_PIXEL = 100.0 / PIXELS_PER_100_UM  # ~0,4405 µm/px

# Recortes de salida
OUTPUT_SIZE = (256, 256)  # ancho x alto en px
OUTPUT_FORMAT = "png"
BACKGROUND_COLOR = (255, 255, 255)

# Imagen anotada (colores en BGR)
ANNOTATION_COLOR = (0, 255, 0)
ANNOTATION_THICKNESS = 2
ANNOTATION_FONT_SCALE = 0.7
ANNOTATION_FONT_COLOR = (0, 0, 255)

# Detección y filtrado de contornos. Si cambia el microscopio o la calidad de
# las fotos, conviene revisarlos con diagnose_image.py.

# Desenfoque gaussiano previo a Otsu. Un núcleo más grande baja el ruido pero
# puede unir granos vecinos.
BLUR_KERNEL_SIZE = 5

# CLAHE: iguala el contraste local antes de binarizar
CLAHE_CLIP_LIMIT = 2.0
CLAHE_TILE_SIZE = (8, 8)

MORPH_KERNEL_SIZE = 5

# Núcleo con el que se estima el fondo de iluminación (tiene que ser impar).
# Debe ser bastante más grande que un grano para captar sólo la iluminación.
BG_BLUR_KERNEL_SIZE = 151

# Área del contorno en px². Por debajo es suciedad; por encima, granos
# fusionados u otros artefactos.
MIN_CONTOUR_AREA = 1000
MAX_CONTOUR_AREA = 100000

# Circularidad = 4π·área / perímetro² (1 es un círculo perfecto)
MIN_CIRCULARITY = 0.4

# Solidez = área / área de la envolvente convexa. Valores bajos indican
# protuberancias o granos pegados.
MIN_SOLIDITY = 0.85

# Extent = área / área del rectángulo envolvente (un círculo da ~0,785)
MIN_EXTENT = 0.5

# Margen alrededor del grano al recortar, como fracción del rectángulo envolvente
EXTRACTION_PADDING = 0.15

WORKERS = 1

_EXAMPLES = """\
Ejemplos:
  python -m segmentacion.main --input-dir data/original --output-dir data/segmentacion
  python -m segmentacion.main --input-dir data/new_merged_old --output-dir results/run1 --workers 4
  python -m segmentacion.main --input-dir data/original --output-dir out --color-norm-method percentile
  python -m segmentacion.main --input-dir /abs/path/images --output-dir /abs/path/out --um-per-pixel 0.5
  python -m segmentacion.main --input-dir data/original --output-dir out --min-area 500 --max-area 80000
  python -m segmentacion.main --input-dir data/original --output-dir out --debug
  python -m segmentacion.main --input-dir data/original --output-dir out --min-solidity 0.9
  python -m segmentacion.main --input-dir data/zips/full_dataset --output-dir results/relaxed --relax-filters
  python -m segmentacion.main --input-dir data/zips/full_dataset --output-dir results/dual --dual-polarity
"""


def parse_args(argv=None):
    """Lee los argumentos y actualiza las variables globales del módulo."""
    global INPUT_DIR, OUTPUT_DIR, ANNOTATED_DIR, CROPS_RAW_DIR, CROPS_COLOR_NORM_DIR, DEBUG_DIR
    global RUN_TIMESTAMP, UM_PER_PIXEL, COLOR_NORM_METHOD, DEBUG_DATASET, RELAX_FILTERS, DUAL_POLARITY
    global MIN_CONTOUR_AREA, MAX_CONTOUR_AREA, MIN_CIRCULARITY, MIN_SOLIDITY, MIN_EXTENT, WORKERS

    parser = argparse.ArgumentParser(
        description="Segmentación de granos de polen con corrección de iluminación",
        epilog=_EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--input-dir", type=Path, required=True,
                        help="Carpeta con las fotografías TIFF")
    parser.add_argument("--output-dir", type=Path, required=True,
                        help="Carpeta donde se escriben los resultados")
    parser.add_argument("--color-norm-method", choices=["mean_std", "percentile"],
                        default=COLOR_NORM_METHOD,
                        help="Normalización de color de crops_color_normalized")
    parser.add_argument("--um-per-pixel", type=float, default=UM_PER_PIXEL,
                        help="Calibración de escala (µm por píxel)")
    parser.add_argument("--min-area", type=int, default=MIN_CONTOUR_AREA,
                        help="Área mínima del contorno en px²")
    parser.add_argument("--max-area", type=int, default=MAX_CONTOUR_AREA,
                        help="Área máxima del contorno en px²")
    parser.add_argument("--min-circularity", type=float, default=MIN_CIRCULARITY,
                        help="Circularidad mínima (0-1)")
    parser.add_argument("--min-solidity", type=float, default=MIN_SOLIDITY,
                        help="Solidez mínima: área / área de la envolvente convexa")
    parser.add_argument("--min-extent", type=float, default=MIN_EXTENT,
                        help="Extent mínimo: área / área del rectángulo envolvente")
    parser.add_argument("--workers", type=int, default=WORKERS,
                        help="Procesos en paralelo (1 = secuencial)")
    parser.add_argument("--debug", action="store_true",
                        help="Guarda en debug/ los recortes con el contorno dibujado")
    parser.add_argument("--relax-filters", action="store_true",
                        help="Umbrales más permisivos (circ=0.3, sol=0.75, ext=0.4) para fotos difíciles")
    parser.add_argument("--dual-polarity", action="store_true",
                        help="Prueba las dos polaridades del umbral y usa la que da más contornos válidos")

    args = parser.parse_args(argv)

    if args.relax_filters:
        args.min_circularity = 0.3
        args.min_solidity = 0.75
        args.min_extent = 0.4

    RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")

    INPUT_DIR = args.input_dir.resolve()
    OUTPUT_DIR = args.output_dir.resolve() / f"run_{RUN_TIMESTAMP}"
    ANNOTATED_DIR = OUTPUT_DIR / "annotated"
    CROPS_RAW_DIR = OUTPUT_DIR / "crops_raw"
    CROPS_COLOR_NORM_DIR = OUTPUT_DIR / "crops_color_normalized"
    DEBUG_DIR = OUTPUT_DIR / "debug"
    COLOR_NORM_METHOD = args.color_norm_method
    UM_PER_PIXEL = args.um_per_pixel
    MIN_CONTOUR_AREA = args.min_area
    MAX_CONTOUR_AREA = args.max_area
    MIN_CIRCULARITY = args.min_circularity
    MIN_SOLIDITY = args.min_solidity
    MIN_EXTENT = args.min_extent
    WORKERS = args.workers
    DEBUG_DATASET = args.debug
    RELAX_FILTERS = args.relax_filters
    DUAL_POLARITY = args.dual_polarity

    return args
