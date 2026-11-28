#!/usr/bin/env python3
"""Ranking de las 16 configuraciones con todas las clases y sin las excluidas.

Lee la salida por corrida de class_exclusion_sensitivity (las 28 clases: se
sacan las imágenes cuya clase real es una excluida y se vuelve a tomar el argmax
sobre las columnas que quedan, sin reentrenar) y pone lado a lado, para cada
configuración, la exactitud de test con todas las clases y con las restantes:
media y desvío entre semillas, diferencia en pp y puesto en cada ranking. Como
control, la exactitud con todas las clases de cada corrida tiene que coincidir
con all_seeds_results.csv.

Salida: <base-output-dir>/analysis/class_exclusion_ranking.csv, ordenada por
la exactitud media con las clases restantes.

Uso (después de class_exclusion_sensitivity):
  python -m clasificacion.analysis.class_exclusion_ranking --base-output-dir results/clasificacion/main_factorial
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

CFG = ["model", "grayscale", "use_pollen_size"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-output-dir", default=str(Path("results") / "clasificacion" / "main_factorial"))
    args = ap.parse_args()
    base = Path(args.base_output_dir)
    analysis = base / "analysis"

    runs = pd.read_csv(analysis / "class_exclusion_by_run.csv")
    ref = pd.read_csv(base / "all_seeds_results.csv")[["seed", *CFG, "test_acc"]]
    chk = runs.merge(ref, on=["seed", *CFG], how="outer", indicator=True)
    if (chk["_merge"] != "both").any():
        raise SystemExit("Las corridas de class_exclusion_by_run.csv y all_seeds_results.csv no coinciden.")
    gap = np.abs(chk["test_acc_full"] - chk["test_acc"]).max()
    if gap > 1e-6:
        raise SystemExit(f"La exactitud con todas las clases no coincide con all_seeds_results.csv (diferencia máxima {gap}).")
    print(f"{len(runs)} corridas; la exactitud con todas las clases coincide con all_seeds_results.csv (diferencia máxima {gap:.1e})")

    agg = runs.groupby(CFG).agg(
        n_seeds=("seed", "size"),
        n_test_full=("n_test_full", "first"),
        n_test_kept=("n_test_kept", "first"),
        test_acc_full_mean=("test_acc_full", "mean"),
        test_acc_full_std=("test_acc_full", "std"),
        test_acc_kept_mean=("test_acc_kept", "mean"),
        test_acc_kept_std=("test_acc_kept", "std"),
    ).reset_index()
    for c in agg.columns:
        if c.startswith("test_acc"):
            agg[c] *= 100
    agg["delta_pp"] = agg["test_acc_kept_mean"] - agg["test_acc_full_mean"]
    agg["rank_full"] = agg["test_acc_full_mean"].rank(ascending=False, method="min").astype(int)
    agg["rank_kept"] = agg["test_acc_kept_mean"].rank(ascending=False, method="min").astype(int)
    agg = agg.sort_values("test_acc_kept_mean", ascending=False).reset_index(drop=True)

    out = analysis / "class_exclusion_ranking.csv"
    agg.to_csv(out, index=False)
    print(agg.round(2).to_string(index=False))
    print(f"Escrito {out}")


if __name__ == "__main__":
    main()
