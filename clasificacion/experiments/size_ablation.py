"""Ablación del tamaño calibrado (sección 4.2.6): ¿ayuda el tamaño del grano?

Para cada modelo se corre la misma configuración en gris dos veces, con y sin
el metadato de tamaño, y se informa la diferencia. run_experiment vuelve a
fijar la semilla antes de armar los datos, así que las dos corridas de cada
par comparten la división y la inicialización; la diferencia se debe sólo al
tamaño.

Dos condiciones son necesarias:

* META_NORM queda fijo en "fixed". BatchNorm1d normaliza el tamaño de un grano
  contra los demás granos del lote, de modo que el mismo grano da valores
  distintos según con quién le toque. FixedStandardize1d usa la media y el
  desvío del entrenamiento, calculados una sola vez.
* Hace falta --metadata-csv. Sin él, el tamaño se mediría sobre el recorte
  reescalado a 256x256, que es casi constante; en ese caso el script se corta.

Con --group-aware-val la validación son vidrios completos. Eso saca 13 de los
63 vidrios de entrenamiento, así que las exactitudes absolutas no se pueden
comparar con las del experimento principal; sólo vale el contraste con y sin
tamaño dentro de este protocolo.

Uso (una vez por semilla):
    python -m clasificacion.experiments.size_ablation --dataset-path RUTA/full_data \
        --models densenet121 --group-aware-val --seed 42 \
        --output-dir results/clasificacion/size_ablation/seed_42

clasificacion.analysis.size_ablation_tables junta los resúmenes.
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


def main():
    ap = argparse.ArgumentParser(description="Ablación del tamaño con META_NORM=fixed.")
    add_common_args(ap)
    ap.add_argument("--models", default="densenet121,efficientnet_b0")
    ap.add_argument("--group-aware-val", action="store_true",
                    help="Validación por vidrios completos.")
    ap.add_argument("--size-mode", choices=["scalar", "calibrated"], default="calibrated",
                    help="scalar: área en px²; calibrated: vector en µm.")
    args = ap.parse_args()

    configure(args, group_aware_val=args.group_aware_val)
    Config.META_NORM = "fixed"
    Config.SIZE_FEATURE_MODE = args.size_mode
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    if not args.metadata_csv:
        raise SystemExit("Hace falta --metadata-csv (de ahí sale el tamaño).")

    rows = []
    for model_name in models:
        for use_size in (True, False):
            print(f"\n=== {model_name} | gray | size={use_size} | META_NORM=fixed ===")
            res = run_experiment(model_name, grayscale=True, use_pollen_size=use_size)
            rows.append({
                "model": model_name,
                "seed": args.seed,
                "group_aware_val": args.group_aware_val,
                "metadata_csv": os.path.basename(args.metadata_csv or ""),
                "use_pollen_size": use_size,
                "meta_norm": "fixed",
                "size_mode": args.size_mode,
                "size_dim": getattr(Config, "SIZE_FEATURE_DIM", 1) if use_size else 0,
                "val_acc": res["val_acc"],
                "test_acc": res["test_acc"],
                "test_macro_f1": res["test_macro_f1"],
                "test_balanced_accuracy": res["test_balanced_accuracy"],
            })

    out = os.path.join(args.output_dir, "size_ablation_fixed_summary.csv")
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    print(f"\nResumen en {out}")
    # diferencia con tamaño menos sin tamaño, por modelo
    for model_name in models:
        sub = df[df.model == model_name].set_index("use_pollen_size")
        if True in sub.index and False in sub.index:
            d = sub.loc[True, "test_acc"] - sub.loc[False, "test_acc"]
            print(f"  {model_name}: Δtest_acc(size - nosize) = {d*100:+.2f} pp")


if __name__ == "__main__":
    main()
