#!/usr/bin/env python3
"""Detalle por pliegue de la validación cruzada por vidrio positivo (tabla 4.21).

Sólo lee resultados existentes; no se reentrena nada.

Entradas
  <loo-dir>/binary_cv_per_fold.csv       24 pliegues, DenseNet-121 gris sin tamaño, semilla 42
  <fixed-dir>/binary_summary.csv         test fijo, 5 taxones x 5 semillas (sección 4.4.2)

Salidas, en <loo-dir>/analysis/
  loo_per_fold.csv          una fila por pliegue: taxón, vidrio de test, positivos y
                            negativos, VP FN VN FP, sensibilidad, especificidad,
                            precisión y exactitud balanceada (recalculadas desde los
                            conteos y comparadas con las guardadas)
  loo_n_pos_sorted.csv      pliegues ordenados por cantidad de granos positivos de test
  loo_by_taxon_min_pos.csv  por taxón, media y desvío entre pliegues de exactitud
                            balanceada, sensibilidad y precisión, con todos los
                            pliegues (min_pos = 0, la tabla 4.21) y sólo con los que
                            tienen al menos min_pos positivos de test (10, 20, 30);
                            lista los vidrios que quedan afuera en cada umbral
  loo_pooled.csv            por taxón, VP FN VN FP sumados sobre los pliegues y las
                            métricas calculadas con esos totales
  fixed_test_by_taxon.csv   test fijo: exactitud balanceada, sensibilidad y precisión
                            de la clase positiva, media y desvío sobre las 5 semillas

El desvío es el muestral (ddof = 1), como en la tabla 4.21; con un solo pliegue
da NaN. La precisión es NaN si en un pliegue no hay predicciones positivas.

Uso:
  python -m clasificacion.analysis.binary_loo_breakdown \
      --loo-dir results/clasificacion/binary_loo_cv --fixed-dir results/clasificacion/binary_one_vs_rest
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

THRESHOLDS = [0, 10, 20, 30]
METRICS = ["balanced_accuracy", "recall", "precision"]


def _div(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / b, np.nan)


def _metrics(tp, fn, tn, fp) -> dict:
    recall = _div(tp, tp + fn)
    spec = _div(tn, tn + fp)
    return {
        "recall": recall,
        "specificity": spec,
        "precision": _div(tp, tp + fp),
        "balanced_accuracy": (recall + spec) / 2,
    }


def _mean_sd(df: pd.DataFrame, prefix: str = "") -> dict:
    out = {}
    for m in METRICS:
        v = df[m].dropna()
        out[f"{prefix}{m}_mean"] = v.mean() * 100 if len(v) else np.nan
        out[f"{prefix}{m}_std"] = v.std(ddof=1) * 100 if len(v) > 1 else np.nan
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--loo-dir", default=str(Path("results") / "clasificacion" / "binary_loo_cv"))
    ap.add_argument("--fixed-dir", default=str(Path("results") / "clasificacion" / "binary_one_vs_rest"))
    args = ap.parse_args()
    loo_dir, fixed_dir = Path(args.loo_dir), Path(args.fixed_dir)
    out_dir = loo_dir / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tabla por pliegue
    raw = pd.read_csv(loo_dir / "binary_cv_per_fold.csv", dtype={"positive_test_glass": str})
    folds = raw[["target", "fold_idx", "positive_test_glass", "n_test_pos", "n_test_neg",
                 "tp", "fn", "tn", "fp"]].copy()
    for c in ["n_test_pos", "n_test_neg", "tp", "fn", "tn", "fp"]:
        folds[c] = folds[c].astype(int)
    if not ((folds.tp + folds.fn == folds.n_test_pos) & (folds.tn + folds.fp == folds.n_test_neg)).all():
        raise SystemExit("Los conteos de la matriz de confusión no suman n_test_pos / n_test_neg.")
    m = _metrics(folds.tp, folds.fn, folds.tn, folds.fp)
    for k, v in m.items():
        folds[k] = v
    for k in ("recall", "precision", "balanced_accuracy"):
        gap = np.nanmax(np.abs(folds[k] - raw[k]))
        if gap > 1e-9:
            raise SystemExit(f"{k} recalculado no coincide con el guardado (diferencia máxima {gap}).")
    folds.to_csv(out_dir / "loo_per_fold.csv", index=False)
    print(f"{len(folds)} pliegues; las métricas recalculadas coinciden con las guardadas.\n")
    show = folds.copy()
    for k in m:
        show[k] = (show[k] * 100).round(2)
    print(show.drop(columns="fold_idx").to_string(index=False))

    # 2. Granos positivos de test por pliegue
    srt = folds[["n_test_pos", "target", "positive_test_glass"]].sort_values(
        ["n_test_pos", "target"]).reset_index(drop=True)
    srt.to_csv(out_dir / "loo_n_pos_sorted.csv", index=False)
    print("\nGranos positivos de test por pliegue, ordenados:\n", srt.to_string(index=False))

    # 3a-b. Por taxón, con todos los pliegues y con los que superan un mínimo de positivos
    rows = []
    for taxon, g in folds.groupby("target", sort=False):
        for thr in THRESHOLDS:
            kept = g[g.n_test_pos >= thr]
            dropped = g[g.n_test_pos < thr]
            rows.append({
                "target": taxon, "min_pos": thr, "n_folds": len(kept),
                "dropped_glasses": ";".join(f"{r.positive_test_glass}(n={r.n_test_pos})"
                                            for r in dropped.itertuples()),
                **_mean_sd(kept),
            })
    by_thr = pd.DataFrame(rows)
    by_thr.to_csv(out_dir / "loo_by_taxon_min_pos.csv", index=False)
    print("\nPor taxón, según el mínimo de positivos de test (%):\n", by_thr.round(2).to_string(index=False))

    # 3c. Conteos sumados
    pooled = folds.groupby("target", sort=False)[["n_test_pos", "n_test_neg", "tp", "fn", "tn", "fp"]].sum()
    pm = _metrics(pooled.tp, pooled.fn, pooled.tn, pooled.fp)
    for k, v in pm.items():
        pooled[k] = v * 100
    pooled.insert(0, "n_folds", folds.groupby("target", sort=False).size())
    pooled = pooled.reset_index()
    pooled.to_csv(out_dir / "loo_pooled.csv", index=False)
    print("\nSumando los pliegues (%):\n", pooled.round(2).to_string(index=False))

    # 4. Test fijo
    fx = pd.read_csv(fixed_dir / "binary_summary.csv")
    fx = fx[fx.row_type == "run"]
    frows = []
    for taxon, g in fx.groupby("target", sort=False):
        frows.append({"target": taxon, "n_seeds": len(g), **_mean_sd(g)})
    fixed = pd.DataFrame(frows)
    fixed.to_csv(out_dir / "fixed_test_by_taxon.csv", index=False)
    print("\nTest fijo, media y desvío entre semillas (%):\n", fixed.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
