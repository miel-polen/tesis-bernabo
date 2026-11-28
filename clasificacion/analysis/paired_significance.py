#!/usr/bin/env python3
"""Comparación pareada de configuraciones con la prueba de McNemar.

aggregate_5_seeds.py compara configuraciones con t de Welch sobre el test_acc de
las 5 semillas. Pero todas las semillas usan el mismo test (los mismos vidrios y
las mismas imágenes), así que las muestras no son independientes, y con n = 5 esa
prueba mide sobre todo el ruido de optimización. Acá se compara, imagen por
imagen, si cada configuración acierta o no (voto mayoritario entre semillas),
con la prueba de McNemar y FDR de Benjamini-Hochberg sobre todos los pares.

Si se le pasa un CSV con resultados por pliegue de una validación cruzada por
vidrios (--cv-fold-results), agrega una t pareada entre pliegues.

Usa los test_predictions.csv que escribe train.py.

Uso:
  python -m clasificacion.analysis.paired_significance --base-output-dir results/clasificacion/main_factorial
"""

import argparse
import itertools
import os
import re
import sys
from datetime import datetime

import numpy as np
import pandas as pd
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from clasificacion.analysis.aggregate_5_seeds import _benjamini_hochberg  # noqa: E402

EXP_RE = re.compile(
    r"^(resnet50|densenet121|efficientnet_b0|mobilenet_v3_large)_"
    r"(gray|rgb)_(nosize|size)_"
)


def parse_config_from_dirname(name):
    """Saca (modelo, gris, usa_tamaño) del nombre de la carpeta de una corrida."""
    m = EXP_RE.match(name)
    if not m:
        return None
    return m.group(1), m.group(2) == "gray", m.group(3) == "size"


def config_label(model, grayscale, use_size):
    return f"{model}|gray={grayscale}|size={use_size}"


def discover_predictions(base_output_dir):
    """config_label -> lista de test_predictions.csv (uno por semilla)."""
    configs = {}
    for seed_name in sorted(os.listdir(base_output_dir)):
        seed_dir = os.path.join(base_output_dir, seed_name)
        if not (os.path.isdir(seed_dir) and seed_name.startswith("seed_")):
            continue
        for exp_name in sorted(os.listdir(seed_dir)):
            exp_dir = os.path.join(seed_dir, exp_name)
            pred_csv = os.path.join(exp_dir, "test_predictions.csv")
            if not os.path.isfile(pred_csv):
                continue
            parsed = parse_config_from_dirname(exp_name)
            if parsed is None:
                continue
            label = config_label(*parsed)
            configs.setdefault(label, []).append(pred_csv)
    return configs


def per_image_correct(pred_csv_paths):
    """Diccionario image_path -> 1 si la mayoría de las semillas acierta, 0 si no.

    Cada CSV tiene las columnas image_path, true_idx y pred_idx. Los empates
    cuentan como acierto.
    """
    per_image_votes = {}
    per_image_count = {}
    for path in pred_csv_paths:
        df = pd.read_csv(path, usecols=["image_path", "true_idx", "pred_idx"])
        correct = (df["true_idx"] == df["pred_idx"]).astype(int)
        for img, c in zip(df["image_path"].tolist(), correct.tolist()):
            per_image_votes[img] = per_image_votes.get(img, 0) + c
            per_image_count[img] = per_image_count.get(img, 0) + 1
    return {
        img: int(per_image_votes[img] * 2 >= per_image_count[img])
        for img in per_image_votes
    }


def mcnemar_test(b, c):
    """Prueba de McNemar con los pares discordantes b (A falla, B acierta) y c (al revés).

    Si b + c < 25 usa la binomial exacta; si no, chi cuadrado con corrección de
    continuidad. Devuelve (estadístico, p).
    """
    n = b + c
    if n == 0:
        return 0.0, 1.0
    if n < 25:
        # exacta: binomial bilateral con p = 0,5
        k = min(b, c)
        p = float(stats.binomtest(k, n, 0.5, alternative="two-sided").pvalue)
        return float(k), p
    stat = (abs(b - c) - 1.0) ** 2 / n
    p = float(stats.chi2.sf(stat, df=1))
    return float(stat), p


def pairwise_mcnemar(configs_correct):
    """McNemar para todos los pares, sobre las imágenes en común, con FDR-BH."""
    labels = sorted(configs_correct)
    rows = []
    pvals = []
    for a, b in itertools.combinations(labels, 2):
        ca, cb = configs_correct[a], configs_correct[b]
        shared = sorted(set(ca) & set(cb))
        n = len(shared)
        # pares discordantes
        a_right_b_wrong = sum(1 for img in shared if ca[img] == 1 and cb[img] == 0)
        a_wrong_b_right = sum(1 for img in shared if ca[img] == 0 and cb[img] == 1)
        both_right = sum(1 for img in shared if ca[img] == 1 and cb[img] == 1)
        both_wrong = sum(1 for img in shared if ca[img] == 0 and cb[img] == 0)
        stat, p = mcnemar_test(a_wrong_b_right, a_right_b_wrong)
        acc_a = (both_right + a_right_b_wrong) / n if n else float("nan")
        acc_b = (both_right + a_wrong_b_right) / n if n else float("nan")
        rows.append({
            "a_label": a,
            "b_label": b,
            "n_shared_images": n,
            "a_acc": acc_a,
            "b_acc": acc_b,
            "acc_diff_a_minus_b": acc_a - acc_b,
            "both_right": both_right,
            "both_wrong": both_wrong,
            "a_right_b_wrong": a_right_b_wrong,
            "a_wrong_b_right": a_wrong_b_right,
            "mcnemar_stat": stat,
            "p_value": p,
        })
        pvals.append(p)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_value_fdr_bh"] = _benjamini_hochberg(pvals)
    out["significant_0_05_fdr"] = out["p_value_fdr_bh"] < 0.05
    out = out.sort_values("p_value_fdr_bh", na_position="last").reset_index(drop=True)
    return out


def paired_t_over_folds(cv_fold_csv, metric="test_acc"):
    """t pareada entre configuraciones sobre los pliegues de una validación cruzada.

    El CSV tiene que tener una columna que identifique la configuración, una
    columna fold y la métrica. Devuelve la tabla de pares con FDR-BH, o None si
    no se puede usar.
    """
    if not cv_fold_csv or not os.path.isfile(cv_fold_csv):
        return None
    df = pd.read_csv(cv_fold_csv)
    cfg_col = next((c for c in ("config_label", "config", "model") if c in df.columns), None)
    if cfg_col is None or "fold" not in df.columns or metric not in df.columns:
        print(f"Aviso: al CSV de pliegues le faltan columnas; no se hace la t pareada.")
        return None

    pivot = df.pivot_table(index="fold", columns=cfg_col, values=metric)
    labels = list(pivot.columns)
    rows, pvals = [], []
    for a, b in itertools.combinations(labels, 2):
        paired = pivot[[a, b]].dropna()
        if len(paired) < 2:
            continue
        tstat, p = stats.ttest_rel(paired[a], paired[b])
        rows.append({
            "a_label": a, "b_label": b, "n_folds": len(paired),
            "a_mean": float(paired[a].mean()), "b_mean": float(paired[b].mean()),
            "mean_diff": float((paired[a] - paired[b]).mean()),
            "t_stat": float(tstat), "p_value": float(p),
        })
        pvals.append(float(p))
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["p_value_fdr_bh"] = _benjamini_hochberg(pvals)
    out["significant_0_05_fdr"] = out["p_value_fdr_bh"] < 0.05
    return out.sort_values("p_value_fdr_bh", na_position="last").reset_index(drop=True)


METHOD_NOTE = """\
## Nota sobre el método

aggregate_5_seeds.py aplica t de Welch sobre el `test_acc` de 5 semillas. Esa prueba
sobreestima la significancia por dos motivos: las 5 semillas comparten el mismo test, así
que las muestras de cada configuración no son independientes; y con n = 5 mide sobre todo
el ruido de optimización, no la generalización a vidrios nuevos.

Acá se usa la prueba de McNemar sobre los aciertos y errores de cada imagen del test, con
corrección FDR-BH. Si hay resultados por pliegue de una validación cruzada por vidrios, se
agrega una t pareada entre pliegues.
"""


def write_report(report_path, source, mcnemar_df, ttest_df):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines = [
        "# Comparación pareada de configuraciones (McNemar + FDR)",
        "",
        f"Generado: {ts}",
        f"Fuente de predicciones: `{source}`",
        "",
        METHOD_NOTE,
        "## Resultados McNemar",
    ]
    if mcnemar_df is None or mcnemar_df.empty:
        lines.append("- No hay predicciones por imagen (`test_predictions.csv`).")
    else:
        n_sig = int((mcnemar_df["significant_0_05_fdr"] == True).sum())  # noqa: E712
        lines.append(f"- Pares comparados: {len(mcnemar_df)}")
        lines.append(f"- Significativos (FDR < 0,05): {n_sig}")
    lines.append("")
    lines.append("## t pareada sobre pliegues (validación cruzada por vidrio)")
    if ttest_df is None:
        lines.append("- No se pasaron resultados por pliegue (--cv-fold-results).")
    elif ttest_df.empty:
        lines.append("- No alcanzan los pliegues para la t pareada.")
    else:
        n_sig = int((ttest_df["significant_0_05_fdr"] == True).sum())  # noqa: E712
        lines.append(f"- Pares comparados: {len(ttest_df)}; significativos (FDR < 0,05): {n_sig}")
    lines.append("")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-output-dir", required=True,
                        help="Carpeta con seed_*/<corrida>/test_predictions.csv")
    parser.add_argument("--cv-fold-results", default=None,
                        help="CSV opcional con resultados por pliegue, para la t pareada.")
    parser.add_argument("--metric", default="test_acc",
                        help="Métrica para la t pareada.")
    args = parser.parse_args()

    base = os.path.normpath(args.base_output_dir)
    if not os.path.isdir(base):
        print(f"Error: no existe la carpeta {base}", file=sys.stderr)
        sys.exit(1)

    analysis_dir = os.path.join(base, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)

    configs = discover_predictions(base)
    mcnemar_df = None
    if not configs:
        print("Aviso: no hay ningún test_predictions.csv; no se puede hacer McNemar.")
    else:
        print(f"{len(configs)} configuraciones con predicciones por imagen.")
        configs_correct = {lbl: per_image_correct(paths) for lbl, paths in configs.items()}
        mcnemar_df = pairwise_mcnemar(configs_correct)
        out_csv = os.path.join(analysis_dir, "pairwise_mcnemar_test_acc.csv")
        mcnemar_df.to_csv(out_csv, index=False)
        print(f"Escrito {out_csv}")

    ttest_df = paired_t_over_folds(args.cv_fold_results, metric=args.metric)
    if ttest_df is not None and not ttest_df.empty:
        out_csv = os.path.join(analysis_dir, "pairwise_paired_ttest_folds.csv")
        ttest_df.to_csv(out_csv, index=False)
        print(f"Escrito {out_csv}")

    report_path = os.path.join(analysis_dir, "paired_comparison_report.md")
    write_report(report_path, base, mcnemar_df, ttest_df)
    print(f"Escrito {report_path}")


if __name__ == "__main__":
    main()
