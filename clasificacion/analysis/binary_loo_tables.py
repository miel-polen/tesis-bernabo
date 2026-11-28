#!/usr/bin/env python3
"""Junta los resultados de la validación cruzada por vidrio positivo y los compara con el test fijo.

Lee los metrics.json de cada pliegue, escribe binary_cv_summary.csv y
binary_cv_per_fold.csv y, si se le pasa la carpeta, agrega las medias por
taxón de binary_one_vs_rest/binary_summary.csv.

Uso:
  python -m clasificacion.analysis.binary_loo_tables \
      --cv-dir results/clasificacion/binary_loo_cv \
      --fixed-dir results/clasificacion/binary_one_vs_rest
"""

import argparse
import glob
import json
import os
import sys

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from clasificacion.experiments.binary_one_vs_rest import METRIC_KEYS  # noqa: E402


def _load_fold_metrics(cv_dir):
    pattern = os.path.join(cv_dir, "*", "fold_*", "metrics.json")
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            m = json.load(f)
        parts = path.split(os.sep)
        fold_dir = parts[-2]
        target = parts[-3]
        m.setdefault("target", target)
        m["fold_dir"] = fold_dir
        m["metrics_path"] = path
        rows.append(m)
    return rows


def _aggregate_by_target(df):
    agg_cols = [c for c in METRIC_KEYS if c in df.columns]
    count_cols = ["n_train_pos", "n_train_neg", "n_test_pos", "n_test_neg"]
    agg_cols += [c for c in count_cols if c in df.columns]

    summary_rows = []
    for target in sorted(df["target"].unique()):
        sub = df[df["target"] == target]
        mean_row = {"target": target, "row_type": "aggregate", "stat": "mean"}
        std_row = {"target": target, "row_type": "aggregate", "stat": "std"}
        mean_row["n_folds"] = len(sub)
        std_row["n_folds"] = len(sub)
        for col in agg_cols:
            mean_row[col] = float(sub[col].mean())
            std_row[col] = float(sub[col].std(ddof=1)) if len(sub) > 1 else 0.0
        summary_rows.extend([mean_row, std_row])
    return pd.DataFrame(summary_rows)


def _load_fixed_means(fixed_dir):
    summary_path = os.path.join(fixed_dir, "binary_summary.csv")
    if not os.path.isfile(summary_path):
        return None
    df = pd.read_csv(summary_path)
    mean_rows = df[df["seed"].astype(str) == "MEAN"].copy()
    if mean_rows.empty:
        return None
    mean_rows = mean_rows.rename(
        columns={c: f"fixed_{c}" for c in METRIC_KEYS if c in mean_rows.columns}
    )
    keep = ["target"] + [c for c in mean_rows.columns if c.startswith("fixed_")]
    return mean_rows[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cv-dir",
        default=os.path.join("results", "clasificacion", "binary_loo_cv"),
        help="Carpeta de salida de binary_loo_cv.",
    )
    parser.add_argument(
        "--fixed-dir",
        default=os.path.join("results", "clasificacion", "binary_one_vs_rest"),
        help="Carpeta de salida de binary_one_vs_rest (opcional, para comparar).",
    )
    args = parser.parse_args()

    cv_dir = os.path.normpath(args.cv_dir)
    rows = _load_fold_metrics(cv_dir)
    if not rows:
        print(f"No hay métricas de pliegues en {cv_dir}", file=sys.stderr)
        sys.exit(1)

    per_fold = pd.DataFrame(rows)
    per_fold_path = os.path.join(cv_dir, "binary_cv_per_fold.csv")
    per_fold.to_csv(per_fold_path, index=False)
    print(f"Escrito {per_fold_path} ({len(per_fold)} pliegues)")

    summary = _aggregate_by_target(per_fold)
    fixed = _load_fixed_means(args.fixed_dir)
    if fixed is not None:
        summary = summary.merge(fixed, on="target", how="left")
        print(f"Agregadas las medias del test fijo de {args.fixed_dir}")

    summary_path = os.path.join(cv_dir, "binary_cv_summary.csv")
    summary.to_csv(summary_path, index=False)
    print(f"Escrito {summary_path}")

    print("\nMedia ± desvío por taxón (exactitud balanceada, F1, sensibilidad):")
    for target in sorted(per_fold["target"].unique()):
        sub = per_fold[per_fold["target"] == target]
        ba = sub["balanced_accuracy"]
        f1 = sub["f1"]
        rec = sub["recall"]
        print(
            f"  {target:25s}  bal_acc={ba.mean():.3f}±{ba.std(ddof=1) if len(sub)>1 else 0:.3f}  "
            f"f1={f1.mean():.3f}±{f1.std(ddof=1) if len(sub)>1 else 0:.3f}  "
            f"recall={rec.mean():.3f}±{rec.std(ddof=1) if len(sub)>1 else 0:.3f}  "
            f"({len(sub)} pliegues)"
        )


if __name__ == "__main__":
    main()
