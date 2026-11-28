"""Experimento principal de la tesis (sección 4.2): 30 clases, diseño factorial.

4 arquitecturas x 2 modos de color x {sin tamaño, con tamaño} = 16
configuraciones, con 5 semillas: 80 corridas. Con tamaño, el modelo recibe el
tamaño del grano calibrado en µm, leído de metadata.csv (por defecto
clasificacion/data/metadata.csv).

La validación se separa por imagen dentro de los vidrios de entrenamiento.
Con --group-aware-val se separa por vidrio (sección 4.2.6).

Uso:
    python -m clasificacion.experiments.main_factorial --dataset-path RUTA/full_data

El diccionario y los metadatos se toman de clasificacion/data si no se indican.
"""

import argparse
import os

import pandas as pd

import os as _os, sys as _sys
_p = _os.path.abspath(__file__)
while _os.path.basename(_p) != "clasificacion" and _p != _os.path.dirname(_p):
    _p = _os.path.dirname(_p)
_repo = _os.path.dirname(_p)  # carpeta que contiene el paquete
if _repo and _repo not in _sys.path:
    _sys.path.insert(0, _repo)

from clasificacion.config import Config
from clasificacion.core.experiment_runner import add_common_args, configure
from clasificacion.core.train import run_experiment

THESIS_SEEDS = "42,123,2026,777,9999"


def main():
    ap = argparse.ArgumentParser(description="Experimento principal (sección 4.2).")
    add_common_args(ap)
    ap.add_argument("--models", default="resnet50,densenet121,efficientnet_b0,mobilenet_v3_large")
    ap.add_argument("--colors", default="gray,rgb")
    ap.add_argument("--sizes", default="no,yes", help="Lista separada por comas de {yes,no}.")
    ap.add_argument("--seeds", default=THESIS_SEEDS)
    ap.add_argument("--group-aware-val", action="store_true",
                    help="Separa la validación por vidrio en vez de por imagen.")
    ap.add_argument("--meta-norm", choices=["batchnorm", "fixed"], default="fixed")
    ap.add_argument("--size-mode", choices=["calibrated", "scalar"], default="calibrated",
                    help="calibrated: µm a partir de metadata.csv.")
    ap.add_argument("--vertical-flip", action="store_true")
    args = ap.parse_args()

    configure(args, group_aware_val=args.group_aware_val)
    Config.META_NORM = args.meta_norm
    Config.SIZE_FEATURE_MODE = args.size_mode
    Config.VERTICAL_FLIP = args.vertical_flip

    models = [m.strip() for m in args.models.split(",") if m.strip()]
    colors = [c.strip() for c in args.colors.split(",") if c.strip()]
    sizes = [s.strip().lower() in ("yes", "true", "1") for s in args.sizes.split(",")]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]

    base = args.output_dir
    # all_seeds_results.csv tiene las columnas que usan aggregate_5_seeds,
    # paired_significance y per_class_recall (model, grayscale, use_pollen_size,
    # split_mode, weight_decay, label_smoothing). Las corridas, con su
    # test_predictions.csv, quedan en seed_<semilla>/.
    all_rows = []
    all_csv = os.path.join(base, "all_seeds_results.csv")
    for seed in seeds:
        Config.SEED = seed
        seed_dir = os.path.join(base, f"seed_{seed}")
        os.makedirs(seed_dir, exist_ok=True)
        Config.OUTPUT_DIR = seed_dir
        seed_rows = []
        for model_name in models:
            for color in colors:
                grayscale = color == "gray"
                for use_size in sizes:
                    if use_size and not Config.METADATA_CSV:
                        print("[omitido] con tamaño hace falta el CSV de metadatos "
                              "(--metadata-csv o data/metadata.csv)")
                        continue
                    print(f"\n=== seed={seed} {model_name} {color} size={use_size} "
                          f"group_aware={args.group_aware_val} meta_norm={args.meta_norm} "
                          f"size_mode={args.size_mode} ===")
                    res = run_experiment(model_name, grayscale=grayscale,
                                         use_pollen_size=use_size)
                    row = {"seed": seed, **res, "group_aware_val": args.group_aware_val,
                           "meta_norm": args.meta_norm, "size_mode": args.size_mode}
                    seed_rows.append(row)
                    all_rows.append(row)
                    pd.DataFrame(seed_rows).to_csv(
                        os.path.join(seed_dir, "benchmark_results.csv"), index=False)
                    pd.DataFrame(all_rows).to_csv(all_csv, index=False)

    print(f"\nExperimento principal terminado -> {all_csv}")
    print("Para resumirlo: python -m clasificacion.analysis.aggregate_5_seeds "
          f"--base-output-dir {base}")


if __name__ == "__main__":
    main()
