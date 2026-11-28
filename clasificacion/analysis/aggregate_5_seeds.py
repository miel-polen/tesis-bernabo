#!/usr/bin/env python3
"""Estadística de las corridas con 5 semillas.

Resume cada configuración (media, desvío e IC 95 %), compara todos los pares
con t de Welch y corrección FDR de Benjamini-Hochberg, y arma el ranking.

Uso:
  python -m clasificacion.analysis.aggregate_5_seeds --base-output-dir results/clasificacion/main_factorial
"""

import argparse
import itertools
import math
import os
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats


DEFAULT_BASE_OUTPUT = os.path.join("results", "clasificacion", "main_factorial")
CONFIG_COLS = [
    "model",
    "grayscale",
    "use_pollen_size",
    "split_mode",
    "weight_decay",
    "label_smoothing",
]
METRIC_COLS = ["val_acc", "test_acc", "val_loss", "test_loss"]
# Métricas macro, menos sensibles al desbalance. Se resumen sólo si están en el CSV.
OPTIONAL_METRIC_COLS = [
    "test_macro_f1",
    "test_balanced_accuracy",
    "test_weighted_f1",
    "val_macro_f1",
    "val_balanced_accuracy",
    "val_weighted_f1",
]


def _discover_seed_csvs(base_output_dir: str):
    seed_csvs = []
    for name in sorted(os.listdir(base_output_dir)):
        path = os.path.join(base_output_dir, name)
        if not os.path.isdir(path):
            continue
        if not name.startswith("seed_"):
            continue
        csv_path = os.path.join(path, "benchmark_results.csv")
        if os.path.isfile(csv_path):
            seed_csvs.append(csv_path)
    return seed_csvs


def _load_results_df(base_output_dir: str):
    aggregate_csv = os.path.join(base_output_dir, "all_seeds_results.csv")
    if os.path.isfile(aggregate_csv):
        df = pd.read_csv(aggregate_csv)
        source = aggregate_csv
    else:
        seed_csvs = _discover_seed_csvs(base_output_dir)
        if not seed_csvs:
            raise FileNotFoundError(
                f"No hay all_seeds_results.csv ni seed_*/benchmark_results.csv en {base_output_dir}"
            )
        frames = []
        for csv_path in seed_csvs:
            seed_name = os.path.basename(os.path.dirname(csv_path))
            seed_val = int(seed_name.replace("seed_", ""))
            run_df = pd.read_csv(csv_path)
            if "seed" not in run_df.columns:
                run_df["seed"] = seed_val
            frames.append(run_df)
        df = pd.concat(frames, ignore_index=True)
        source = "seed CSV files"
    return df, source


def _require_columns(df: pd.DataFrame, columns):
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Faltan columnas: {missing}")


def _format_config_label(row: pd.Series):
    return (
        f"{row['model']}|gray={bool(row['grayscale'])}|"
        f"size={bool(row['use_pollen_size'])}|split={row['split_mode']}|"
        f"wd={row['weight_decay']}|ls={row['label_smoothing']}"
    )


def _summarize_by_config(df: pd.DataFrame):
    grouped = df.groupby(CONFIG_COLS, dropna=False)
    records = []
    for config_values, g in grouped:
        record = dict(zip(CONFIG_COLS, config_values))
        record["n"] = int(len(g))
        metrics_present = METRIC_COLS + [c for c in OPTIONAL_METRIC_COLS if c in g.columns]
        for metric in metrics_present:
            vals = pd.to_numeric(g[metric], errors="coerce").dropna().to_numpy(dtype=float)
            if vals.size == 0:
                record[f"{metric}_mean"] = np.nan
                record[f"{metric}_std"] = np.nan
                record[f"{metric}_min"] = np.nan
                record[f"{metric}_max"] = np.nan
                record[f"{metric}_ci95"] = np.nan
                continue

            mean = float(np.mean(vals))
            std = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            # t de Student con n-1 grados de libertad. Con 5 semillas, usar 1,96
            # achicaría el intervalo cerca de un 29 %.
            ci95 = (
                float(stats.t.ppf(0.975, vals.size - 1) * std / math.sqrt(vals.size))
                if vals.size > 1 else 0.0
            )

            record[f"{metric}_mean"] = mean
            record[f"{metric}_std"] = std
            record[f"{metric}_min"] = float(np.min(vals))
            record[f"{metric}_max"] = float(np.max(vals))
            record[f"{metric}_ci95"] = ci95
        records.append(record)

    out = pd.DataFrame(records)
    if not out.empty:
        out["config_label"] = out.apply(_format_config_label, axis=1)
    return out


def _benjamini_hochberg(pvals):
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: (float("inf") if np.isnan(pvals[i]) else pvals[i]))
    qvals = [np.nan] * m
    prev = 1.0
    for rank, idx in enumerate(reversed(order), start=1):
        p = pvals[idx]
        if np.isnan(p):
            qvals[idx] = np.nan
            continue
        k = m - rank + 1
        val = (p * m) / k
        prev = min(prev, val)
        qvals[idx] = min(prev, 1.0)
    return qvals


def _pairwise_tests(df: pd.DataFrame):
    grouped = list(df.groupby(CONFIG_COLS, dropna=False))
    results = []
    pvals = []
    idx_map = []

    for (cfg_a, g_a), (cfg_b, g_b) in itertools.combinations(grouped, 2):
        a_vals = pd.to_numeric(g_a["test_acc"], errors="coerce").dropna().to_numpy(dtype=float)
        b_vals = pd.to_numeric(g_b["test_acc"], errors="coerce").dropna().to_numpy(dtype=float)

        row = {}
        for i, col in enumerate(CONFIG_COLS):
            row[f"a_{col}"] = cfg_a[i]
            row[f"b_{col}"] = cfg_b[i]
        row["a_label"] = _format_config_label(pd.Series(dict(zip(CONFIG_COLS, cfg_a))))
        row["b_label"] = _format_config_label(pd.Series(dict(zip(CONFIG_COLS, cfg_b))))
        row["a_n"] = int(a_vals.size)
        row["b_n"] = int(b_vals.size)
        row["a_test_acc_mean"] = float(np.mean(a_vals)) if a_vals.size else np.nan
        row["b_test_acc_mean"] = float(np.mean(b_vals)) if b_vals.size else np.nan
        row["mean_diff_a_minus_b"] = (
            row["a_test_acc_mean"] - row["b_test_acc_mean"]
            if not (np.isnan(row["a_test_acc_mean"]) or np.isnan(row["b_test_acc_mean"]))
            else np.nan
        )

        if a_vals.size >= 2 and b_vals.size >= 2:
            tstat, pval = stats.ttest_ind(a_vals, b_vals, equal_var=False, nan_policy="omit")
            row["t_stat"] = float(tstat)
            row["p_value"] = float(pval)
        else:
            row["t_stat"] = np.nan
            row["p_value"] = np.nan

        idx_map.append(len(results))
        pvals.append(row["p_value"])
        results.append(row)

    out = pd.DataFrame(results)
    if out.empty:
        return out

    qvals = _benjamini_hochberg(pvals)
    out["p_value_fdr_bh"] = qvals
    out["significant_0_05_fdr"] = out["p_value_fdr_bh"] < 0.05
    out = out.sort_values(by=["p_value_fdr_bh", "p_value"], na_position="last").reset_index(drop=True)
    return out


def _ranking(summary_df: pd.DataFrame, primary="test_acc"):
    """Ordena las configuraciones por <primary>_mean de mayor a menor.

    Los empates se desempatan por el desvío y después por val_acc. primary es
    "test_acc" salvo que se pida "test_macro_f1"; si esa métrica no está, se usa
    test_acc.
    """
    if summary_df.empty:
        return summary_df.copy()
    rank_df = summary_df.copy()

    if f"{primary}_mean" not in rank_df.columns:
        primary = "test_acc"

    sort_cols = [f"{primary}_mean", f"{primary}_std", "val_acc_mean"]
    sort_cols = [c for c in sort_cols if c in rank_df.columns]
    ascending = [False, True, False][: len(sort_cols)]
    rank_df = rank_df.sort_values(
        by=sort_cols, ascending=ascending, na_position="last",
    ).reset_index(drop=True)
    rank_df["rank"] = np.arange(1, len(rank_df) + 1)
    cols = ["rank", "config_label"] + CONFIG_COLS + [
        "n",
        f"{primary}_mean",
        f"{primary}_std",
        f"{primary}_ci95",
        "test_acc_mean",
        "test_acc_std",
        "test_acc_ci95",
        "test_macro_f1_mean",
        "test_balanced_accuracy_mean",
        "val_acc_mean",
        "val_acc_std",
        "val_acc_ci95",
        "test_loss_mean",
        "val_loss_mean",
    ]
    # sin repetidos y sólo las columnas que existen
    seen = set()
    cols = [c for c in cols if c in rank_df.columns and not (c in seen or seen.add(c))]
    return rank_df[cols]


def _write_report(report_path, source, base_output_dir, summary_df, pairwise_df, ranking_df):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    best_line = "No hay ranking."
    if not ranking_df.empty:
        top = ranking_df.iloc[0]
        best_line = (
            f"Mejor configuración: `{top['config_label']}`, con "
            f"`test_acc_mean={top['test_acc_mean']:.6f}` y "
            f"`test_acc_std={top['test_acc_std']:.6f}`."
        )

    sig_count = 0
    total_tests = 0
    if not pairwise_df.empty:
        total_tests = int(pairwise_df["significant_0_05_fdr"].notna().sum())
        sig_count = int((pairwise_df["significant_0_05_fdr"] == True).sum())  # noqa: E712

    lines = [
        "# Análisis de las corridas con 5 semillas",
        "",
        f"Fecha: {ts}",
        f"Datos: `{source}`",
        f"Carpeta: `{base_output_dir}`",
        "",
        "## Resumen",
        f"- Configuraciones: {len(summary_df)}",
        f"- Comparaciones por pares (t de Welch, FDR-BH): {total_tests}",
        f"- Diferencias significativas con FDR 0,05: {sig_count}",
        f"- {best_line}",
        "",
        "## Archivos",
        "- `summary_by_config.csv`",
        "- `pairwise_significance_test_acc.csv`",
        "- `ranking_report.csv`",
        "",
        "## Notas",
        "- IC 95 %: `t(0.975, n-1) * std / sqrt(n)`.",
        "- Las comparaciones por pares usan sólo `test_acc`.",
        "- Ranking: mayor `test_acc_mean`, después menor `test_acc_std` y después mayor `val_acc_mean`.",
        "",
    ]
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(
        description="Resumen, comparaciones por pares y ranking de las corridas con 5 semillas."
    )
    parser.add_argument(
        "--base-output-dir",
        default=DEFAULT_BASE_OUTPUT,
        help="Carpeta con all_seeds_results.csv o seed_*/benchmark_results.csv",
    )
    args = parser.parse_args()

    base_output_dir = os.path.normpath(args.base_output_dir)
    if not os.path.isdir(base_output_dir):
        raise FileNotFoundError(f"No existe la carpeta {base_output_dir}")

    df, source = _load_results_df(base_output_dir)
    _require_columns(df, CONFIG_COLS + METRIC_COLS)

    # las métricas a número (la semilla no hace falta para lo que sigue)
    for metric in METRIC_COLS + [c for c in OPTIONAL_METRIC_COLS if c in df.columns]:
        df[metric] = pd.to_numeric(df[metric], errors="coerce")

    summary_df = _summarize_by_config(df)
    pairwise_df = _pairwise_tests(df)
    ranking_df = _ranking(summary_df)

    analysis_dir = os.path.join(base_output_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    summary_path = os.path.join(analysis_dir, "summary_by_config.csv")
    pairwise_path = os.path.join(analysis_dir, "pairwise_significance_test_acc.csv")
    ranking_path = os.path.join(analysis_dir, "ranking_report.csv")
    report_path = os.path.join(analysis_dir, "analysis_report.md")

    summary_df.to_csv(summary_path, index=False)
    pairwise_df.to_csv(pairwise_path, index=False)
    ranking_df.to_csv(ranking_path, index=False)
    _write_report(report_path, source, base_output_dir, summary_df, pairwise_df, ranking_df)

    # ranking alternativo por F1 macro, si está
    macro_ranking_path = None
    if "test_macro_f1_mean" in summary_df.columns:
        macro_ranking_df = _ranking(summary_df, primary="test_macro_f1")
        macro_ranking_path = os.path.join(analysis_dir, "ranking_report_macro_f1.csv")
        macro_ranking_df.to_csv(macro_ranking_path, index=False)

    print("Listo.")
    print(f"- {summary_path}")
    print(f"- {pairwise_path}")
    print(f"- {ranking_path}")
    if macro_ranking_path:
        print(f"- {macro_ranking_path}")
    print(f"- {report_path}")


if __name__ == "__main__":
    main()
