import os
import torch


_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.path.join(_PKG_DIR, "data")


def _env(name, default=None):
    """Lee un parámetro de la variable de entorno POLEN_<name>, si existe."""
    return os.environ.get("POLEN_" + name, default)


_DEFAULT_META = os.path.join(_DATA_DIR, "metadata.csv")


class Config:
    SEED = 42

    # Diccionarios, metadata.csv y class_index.csv que vienen con el paquete
    DATA_DIR = _DATA_DIR

    # Carpeta con los recortes de los granos, una subcarpeta por vidrio. No viene
    # con el código por su tamaño; se indica con --dataset-path o POLEN_DATASET_PATH.
    DATASET_PATH = _env("DATASET_PATH", "/data/data3/Polen-4i/guille/full_data")
    # Organización de esa carpeta:
    #   "suffix_splits": carpetas Especie_train / Especie_val
    #   "class_folders": una subcarpeta por clase
    #   "dictionary":    entrenamiento y test según DICTIONARY_CSV (la de la tesis)
    DATASET_LAYOUT = _env("DATASET_LAYOUT", "suffix_splits")
    # En class_folders, junta d338_002 y d338_003 en la clase d338
    FLAT_MERGE_NUMERIC_SUFFIX = _env("FLAT_MERGE_NUMERIC_SUFFIX", "1") == "1"
    # Diccionario de vidrios (obligatorio con DATASET_LAYOUT="dictionary"). Si es
    # sólo un nombre de archivo, se busca en DATA_DIR (ver experiment_runner.configure).
    DICTIONARY_CSV = _env("DICTIONARY_CSV", None)
    OUTPUT_DIR = "results/clasificacion"

    # 227 px = 100 µm con el objetivo de 10x
    PIXELS_TO_UM = 100.0 / 227.0

    # Metadato de tamaño.
    # SIZE_FEATURE_MODE: "scalar" (contour_area_px sin calibrar, una dimensión) o
    # "calibrated" (diámetro equivalente en µm y, si el CSV las tiene, otras medidas
    # de forma). Ver core/size_features.py.
    SIZE_FEATURE_MODE = _env("SIZE_FEATURE_MODE", "scalar")
    SIZE_UM_PER_PX = float(_env("SIZE_UM_PER_PX", str(100.0 / 227.0)))
    # logaritmo de las longitudes en modo calibrado (la distribución tiene cola larga)
    SIZE_LOG_TRANSFORM = _env("SIZE_LOG_TRANSFORM", "1") == "1"
    # granos sin medida: "median" (mediana de cada variable) o "zero"
    SIZE_MISSING = _env("SIZE_MISSING", "median")
    # La fija data_loader.get_dataloaders según las columnas disponibles
    SIZE_FEATURE_DIM = 1

    # Entrenamiento
    BATCH_SIZE = 32
    NUM_EPOCHS = 50  # tope; normalmente corta antes el early stopping
    LEARNING_RATE = 1e-4
    PATIENCE = 5  # épocas sin mejora en validación antes de cortar

    WEIGHT_DECAY = 1e-4
    LABEL_SMOOTHING = 0.1

    # Función de pérdida
    LOSS_TYPE = _env("LOSS_TYPE", "ce")  # "ce" | "weighted_ce" | "focal"
    CLASS_WEIGHTING = _env("CLASS_WEIGHTING", "0") == "1"
    FOCAL_GAMMA = float(_env("FOCAL_GAMMA", "2.0"))

    # Normalización de color de las entradas RGB:
    # "none" (la de la tesis), "reinhard", "per_image_std", "clahe" o "gray_world"
    COLOR_NORM = _env("COLOR_NORM", "none")

    # Normalización del metadato de tamaño: "batchnorm" o "fixed" (media y desvío
    # del entrenamiento, fijos; funciona también con lotes de un solo grano)
    META_NORM = _env("META_NORM", "batchnorm")

    # Variantes de la receta de entrenamiento. Los valores por defecto son los de
    # la tesis.
    AUGMENTATION = _env("AUGMENTATION", "default")  # "default" | "conservative"
    RRC_SCALE = (0.08, 1.0)
    SCHEDULER = _env("SCHEDULER", "plateau")  # "plateau" | "cosine_warmup"
    WARMUP_EPOCHS = int(_env("WARMUP_EPOCHS", "0"))
    FREEZE_BACKBONE_EPOCHS = int(_env("FREEZE_BACKBONE_EPOCHS", "0"))
    BACKBONE_LR_MULT = float(_env("BACKBONE_LR_MULT", "1.0"))
    USE_MIXUP = _env("USE_MIXUP", "0") == "1"
    MIXUP_ALPHA = float(_env("MIXUP_ALPHA", "0.2"))
    MIXUP_MODE = _env("MIXUP_MODE", "mixup")

    # 'train_val' o 'train_test_val' (separa un test del entrenamiento)
    SPLIT_MODE = "train_val"
    TEST_SPLIT_RATIO = 0.2

    # Validación por vidrios completos en vez de por granos al azar, para que el
    # early stopping se decida sobre vidrios que el modelo no vio (sección 4.2.6).
    GROUP_AWARE_VAL = _env("GROUP_AWARE_VAL", "0") == "1"
    VERTICAL_FLIP = _env("VERTICAL_FLIP", "0") == "1"
    LABEL_LEVEL = _env("LABEL_LEVEL", "species")  # "species" | "family"
    TRAIN_SUBSAMPLE_FRAC = float(_env("TRAIN_SUBSAMPLE_FRAC", "1.0"))

    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NUM_WORKERS = 4

    # CSV con el área de cada grano medida por la segmentación sobre la foto
    # original (columnas original_file, grain_id, contour_area_px, ...). Por
    # defecto es data/metadata.csv. Con POLEN_METADATA_CSV="" o "none" el área
    # se mide sobre el recorte, que ya está reescalado a 256x256 y por lo tanto
    # no conserva la escala física.
    METADATA_CSV = _env("METADATA_CSV", _DEFAULT_META if os.path.isfile(_DEFAULT_META) else None)
    if METADATA_CSV in ("", "none", "None"):
        METADATA_CSV = None

    MODELS_TO_RUN = ["resnet50", "densenet121", "efficientnet_b0", "mobilenet_v3_large"]

    @staticmethod
    def get_experiment_name(model_name, grayscale, split_mode):
        mode_str = "gray" if grayscale else "rgb"
        return f"{model_name}_{mode_str}_{split_mode}"
