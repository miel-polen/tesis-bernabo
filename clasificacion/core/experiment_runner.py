"""Configuración común de los experimentos que entrenan modelos.

Apunta Config al conjunto de datos (carpeta, diccionario, metadatos, salida y
semilla) y define los argumentos de línea de comandos que comparten todos los
experimentos. Si el diccionario o el CSV de metadatos se dan sólo por nombre,
se buscan en clasificacion/data.
"""

import argparse
import os

from clasificacion.config import Config


def resolve_data(path):
    """Ruta de un archivo de datos: la misma si existe, si no la busca en Config.DATA_DIR."""
    if not path:
        return path
    if os.path.isabs(path) or os.path.isfile(path):
        return path
    cand = os.path.join(Config.DATA_DIR, path)
    return cand if os.path.isfile(cand) else path


def add_common_args(ap):
    ap.add_argument("--dataset-path", default=Config.DATASET_PATH,
                    help="Carpeta con los recortes, una subcarpeta por vidrio.")
    ap.add_argument("-d", "--dictionary", default="muestras_diccionario.csv",
                    help="Diccionario vidrio -> clase -> uso (si es sólo un nombre, se busca en clasificacion/data).")
    ap.add_argument("--metadata-csv", default=Config.METADATA_CSV,
                    help="CSV con contour_area_px para el metadato de tamaño "
                         "(por defecto clasificacion/data/metadata.csv).")
    ap.add_argument("--output-dir", default=Config.OUTPUT_DIR,
                    help="Carpeta donde se guardan las corridas.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=Config.NUM_EPOCHS)
    return ap


def configure(args, group_aware_val=None):
    """Pasa los argumentos comunes a Config."""
    Config.DATASET_LAYOUT = "dictionary"
    Config.DATASET_PATH = args.dataset_path
    Config.DICTIONARY_CSV = resolve_data(args.dictionary)
    meta = getattr(args, "metadata_csv", None)
    if meta in ("", "none", "None"):
        Config.METADATA_CSV = None
    else:
        Config.METADATA_CSV = resolve_data(meta)
    Config.OUTPUT_DIR = args.output_dir
    Config.SEED = args.seed
    Config.NUM_EPOCHS = args.epochs
    Config.SPLIT_MODE = "train_test_val"  # con diccionario hay entrenamiento, validación y test
    if group_aware_val is not None:
        Config.GROUP_AWARE_VAL = group_aware_val
    os.makedirs(args.output_dir, exist_ok=True)
