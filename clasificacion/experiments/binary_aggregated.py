"""Detección binaria contra la clase agregada (sección 4.4.1).

Para cada uno de los cinco taxones, la clase negativa es Agrupae_Clasum, que
junta todos los demás vidrios, recortada en entrenamiento y en test hasta
igualar a los positivos (JAIIO_BALANCE). 4 arquitecturas x 2 modos de color,
sin tamaño, una semilla (42): 8 configuraciones x 5 taxones = 40 corridas.

Usa los diccionarios data/muestras_diccionario_JAIIO_*_vs_agrupado.csv.

Uso:
    python -m clasificacion.experiments.binary_aggregated --dataset-path RUTA/full_data
"""

import argparse
import itertools
import json
import os
from datetime import datetime

import pandas as pd

import os as _os, sys as _sys
_p = _os.path.abspath(__file__)
while _os.path.basename(_p) != "clasificacion" and _p != _os.path.dirname(_p):
    _p = _os.path.dirname(_p)
_repo = _os.path.dirname(_p)  # carpeta que contiene el paquete
if _repo and _repo not in _sys.path:
    _sys.path.insert(0, _repo)

from clasificacion.config import Config
from clasificacion.core.experiment_runner import resolve_data
from clasificacion.core.train import run_experiment

DEFAULT_DICTIONARIES = [
    "muestras_diccionario_JAIIO_echium_vs_agrupado.csv",
    "muestras_diccionario_JAIIO_lotus_vs_agrupado.csv",
    "muestras_diccionario_JAIIO_scutia_vs_agrupado.csv",
    "muestras_diccionario_JAIIO_heliantus_vs_agrupado.csv",
    "muestras_diccionario_JAIIO_trifolium_vs_agrupado.csv",
]

GRID = {
    "model_name": ["resnet50", "densenet121", "efficientnet_b0", "mobilenet_v3_large"],
    "grayscale": [True, False],
}


def main():
    ap = argparse.ArgumentParser(description="Binarios contra Agrupae (sección 4.4.1).")
    ap.add_argument("--dataset-path", default=Config.DATASET_PATH)
    ap.add_argument("-d", "--dictionary-csv", action="append", default=None,
                    help="Se puede repetir; los nombres sueltos se buscan en clasificacion/data. Por defecto, los 5 taxones.")
    ap.add_argument("--base-output-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=Config.NUM_EPOCHS)
    args = ap.parse_args()

    dicts = [resolve_data(d) for d in (args.dictionary_csv or DEFAULT_DICTIONARIES)]
    Config.DATASET_PATH = args.dataset_path
    Config.DATASET_LAYOUT = "dictionary"
    Config.SPLIT_MODE = "train_test_val"
    Config.JAIIO_BALANCE = True
    Config.SEED = args.seed
    Config.NUM_EPOCHS = args.epochs

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = args.base_output_dir or os.path.join(Config.OUTPUT_DIR, f"binary_aggregated_{ts}")
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "run_info.json"), "w") as f:
        json.dump({"seed": args.seed, "dictionaries": dicts,
                   "jaiio_balance": True, "grid": {k: [str(v) for v in vs] for k, vs in GRID.items()}},
                  f, indent=2)

    combos = [dict(zip(GRID, c)) for c in itertools.product(*GRID.values())]
    all_rows = []
    for csv_path in dicts:
        stem = os.path.splitext(os.path.basename(csv_path))[0]
        csv_dir = os.path.join(run_dir, stem)
        os.makedirs(csv_dir, exist_ok=True)
        Config.DICTIONARY_CSV = csv_path
        Config.OUTPUT_DIR = csv_dir
        print(f"\n========== {stem} ==========")
        for combo in combos:
            print(f"  -> {combo['model_name']} gray={combo['grayscale']}")
            res = run_experiment(combo["model_name"], grayscale=combo["grayscale"],
                                 use_pollen_size=False)
            row = {"dictionary": stem, **combo}
            row.update({k: res.get(k) for k in (
                "val_acc", "test_acc", "test_macro_f1", "test_balanced_accuracy",
                "test_precision", "test_recall", "test_f1")})
            all_rows.append(row)
            pd.DataFrame(all_rows).to_csv(os.path.join(run_dir, "benchmark_results.csv"), index=False)

    print(f"\nBinarios contra Agrupae terminados -> {run_dir}/benchmark_results.csv")


if __name__ == "__main__":
    main()
