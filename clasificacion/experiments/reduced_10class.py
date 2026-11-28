"""Subconjunto de 10 clases (sección 4.3).

Un subconjunto taxonómicamente más homogéneo, de 10 especies. 4 arquitecturas
x 2 modos de color, sin tamaño, una semilla (42): 8 configuraciones. Usa el
diccionario data/muestras_diccionario_JAIIO_10_clases.csv.

Uso:
    python -m clasificacion.experiments.reduced_10class --dataset-path RUTA/full_data
"""

import argparse
import itertools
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

GRID = {
    "model_name": ["resnet50", "densenet121", "efficientnet_b0", "mobilenet_v3_large"],
    "grayscale": [True, False],
}


def main():
    ap = argparse.ArgumentParser(description="Subconjunto de 10 clases (sección 4.3).")
    ap.add_argument("--dataset-path", default=Config.DATASET_PATH)
    ap.add_argument("-d", "--dictionary", default="muestras_diccionario_JAIIO_10_clases.csv")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=Config.NUM_EPOCHS)
    args = ap.parse_args()

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or os.path.join(Config.OUTPUT_DIR, f"reduced_10class_{ts}")
    os.makedirs(out_dir, exist_ok=True)

    Config.DATASET_PATH = args.dataset_path
    Config.DATASET_LAYOUT = "dictionary"
    Config.DICTIONARY_CSV = resolve_data(args.dictionary)
    Config.SPLIT_MODE = "train_test_val"
    Config.SEED = args.seed
    Config.NUM_EPOCHS = args.epochs
    Config.OUTPUT_DIR = out_dir

    combos = [dict(zip(GRID, c)) for c in itertools.product(*GRID.values())]
    rows = []
    for combo in combos:
        print(f"\n=== {combo['model_name']} gray={combo['grayscale']} ===")
        res = run_experiment(combo["model_name"], grayscale=combo["grayscale"],
                             use_pollen_size=False)
        row = dict(combo)
        row.update({k: res.get(k) for k in (
            "val_acc", "test_acc", "test_macro_f1", "test_balanced_accuracy")})
        rows.append(row)
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "benchmark_results.csv"), index=False)

    print(f"\nSubconjunto de 10 clases terminado -> {out_dir}/benchmark_results.csv")


if __name__ == "__main__":
    main()
