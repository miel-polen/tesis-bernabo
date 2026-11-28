#!/usr/bin/env python3
"""ANOVA factorial, Tukey HSD y contrastes de un factor sobre test_acc.

Usa los resultados del experimento principal (4 arquitecturas x 2 modos de color
x 2 opciones de tamaño x 5 semillas = 80 corridas); no se reentrena nada.

1. ANOVA de tres factores sobre test_acc (en puntos porcentuales) con todas las
   interacciones, ols + anova_lm(typ=2). El diseño es balanceado (5 corridas por
   celda), así que los tipos I, II y III coinciden. Eta² parcial =
   SC_término / (SC_término + SC_residual). Supuestos: Shapiro-Wilk sobre los
   residuos y Levene entre las 16 celdas, centrado en la media (el clásico) y en
   la mediana (Brown-Forsythe). Si alguna interacción da p >= 0,05 se ajusta
   también el modelo de efectos principales.
2. Tukey HSD de test_acc entre arquitecturas (80 corridas, 20 por arquitectura).
3. De las comparaciones por pares ya calculadas (pairwise_mcnemar_test_acc.csv,
   McNemar sobre el voto mayoritario por imagen entre semillas, y
   pairwise_significance_test_acc.csv, Welch sobre las 5 semillas, ambas con
   FDR de Benjamini-Hochberg sobre los 120 pares), los pares que difieren sólo
   en la arquitectura (24) y sólo en el color (8). Los p ajustados se toman tal
   como están, es decir, corregidos sobre los 120 pares y no dentro de cada
   subconjunto.

Salidas, en <base-output-dir>/analysis/:
  anova_full.csv, anova_main_effects.csv (sólo si alguna interacción no es
  significativa), anova_assumptions.csv, tukey_architecture.csv,
  pairs_architecture_only.csv, pairs_color_only.csv

Uso:
  python -m clasificacion.analysis.anova_factors --base-output-dir results/clasificacion/main_factorial
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd
from scipy import stats
from statsmodels.formula.api import ols
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.multicomp import pairwise_tukeyhsd

MODEL_ORDER = ["densenet121", "efficientnet_b0", "resnet50", "mobilenet_v3_large"]
ALPHA = 0.05


def _anova_table(df: pd.DataFrame, formula: str) -> tuple[pd.DataFrame, object]:
    fit = ols(formula, data=df).fit()
    tab = anova_lm(fit, typ=2)
    ss_resid = float(tab.loc["Residual", "sum_sq"])
    tab = tab.rename(columns={"sum_sq": "SS", "df": "df", "F": "F", "PR(>F)": "p"})
    tab["partial_eta2"] = tab["SS"] / (tab["SS"] + ss_resid)
    tab.loc["Residual", "partial_eta2"] = float("nan")
    tab["significant_0_05"] = (tab["p"] < ALPHA).astype(object)
    tab.loc["Residual", "significant_0_05"] = ""
    tab.index.name = "term"
    return tab.reset_index(), fit


def _cfg_key(model: str, gray, size) -> tuple[str, bool, bool]:
    return model, str(gray) == "True", str(size) == "True"


def _parse_mcnemar_label(label: str) -> tuple[str, bool, bool]:
    model, g, s = label.split("|")[:3]
    return _cfg_key(model, g.split("=")[1], s.split("=")[1])


def _canon(a, b):
    """Orden de los pares: por arquitectura, gris antes que RGB, sin tamaño primero."""
    rank = lambda k: (MODEL_ORDER.index(k[0]), not k[1], k[2])  # noqa: E731
    return (a, b, 1) if rank(a) <= rank(b) else (b, a, -1)


def _short(k) -> str:
    return f"{k[0]}|{'gris' if k[1] else 'rgb'}|{'tam' if k[2] else 'sin_tam'}"


def _pair_tables(analysis_dir: Path):
    mc = pd.read_csv(analysis_dir / "pairwise_mcnemar_test_acc.csv")
    we = pd.read_csv(analysis_dir / "pairwise_significance_test_acc.csv")

    mc_map = {}
    for r in mc.itertuples():
        a, b, sign = _canon(_parse_mcnemar_label(r.a_label), _parse_mcnemar_label(r.b_label))
        mc_map[(a, b)] = (sign * r.acc_diff_a_minus_b * 100, r.p_value_fdr_bh, r.n_shared_images)
    we_map = {}
    for r in we.itertuples():
        a, b, sign = _canon(_cfg_key(r.a_model, r.a_grayscale, r.a_use_pollen_size),
                            _cfg_key(r.b_model, r.b_grayscale, r.b_use_pollen_size))
        we_map[(a, b)] = (sign * r.mean_diff_a_minus_b * 100, r.p_value_fdr_bh)
    if len(mc_map) != 120 or len(we_map) != 120:
        raise SystemExit(f"Se esperaban 120 pares; hay McNemar={len(mc_map)}, Welch={len(we_map)}")

    def order(p):
        # en bloques por color (gris primero) y tamaño (sin tamaño primero), y después por arquitectura
        a, b = p
        return (not a[1], a[2], MODEL_ORDER.index(a[0]), MODEL_ORDER.index(b[0]), not b[1])

    def rows(pred):
        out = []
        for (a, b) in sorted(mc_map, key=order):
            if not pred(a, b):
                continue
            d_mc, p_mc, n_img = mc_map[(a, b)]
            d_we, p_we = we_map[(a, b)]
            out.append({
                "config_a": _short(a), "config_b": _short(b),
                "delta_acc_welch_pp": d_we, "delta_acc_mcnemar_vote_pp": d_mc,
                "n_shared_images": n_img,
                "p_fdr_mcnemar": p_mc, "sig_mcnemar_0_05": p_mc < ALPHA,
                "p_fdr_welch": p_we, "sig_welch_0_05": p_we < ALPHA,
            })
        return pd.DataFrame(out)

    arch = rows(lambda a, b: a[0] != b[0] and a[1:] == b[1:])
    color = rows(lambda a, b: a[0] == b[0] and a[2] == b[2] and a[1] != b[1])
    return arch, color


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-output-dir",
                        default=str(Path("results") / "clasificacion" / "main_factorial"))
    args = parser.parse_args()
    base_dir = Path(args.base_output_dir)
    analysis_dir = base_dir / "analysis"

    df = pd.read_csv(base_dir / "all_seeds_results.csv")
    df["acc"] = df["test_acc"] * 100
    df["arch"] = df["model"]
    df["color"] = df["grayscale"].map({True: "gris", False: "rgb"})
    df["size"] = df["use_pollen_size"].map({True: "con", False: "sin"})
    cells = df.groupby(["arch", "color", "size"]).size()
    print(f"{len(df)} corridas, {len(cells)} celdas, corridas por celda: {sorted(cells.unique())}")
    if len(df) != 80 or len(cells) != 16 or set(cells) != {5}:
        raise SystemExit("El diseño no es el factorial balanceado 4x2x2x5.")

    # 1. ANOVA
    full, fit = _anova_table(df, "acc ~ C(arch) * C(color) * C(size)")
    full.to_csv(analysis_dir / "anova_full.csv", index=False)
    print("\nModelo completo (tipo II):\n", full.to_string(index=False))

    groups = [g["acc"].to_numpy() for _, g in df.groupby(["arch", "color", "size"])]
    sh = stats.shapiro(fit.resid)
    lev_mean = stats.levene(*groups, center="mean")
    lev_med = stats.levene(*groups, center="median")
    assumptions = pd.DataFrame([
        {"test": "shapiro_residuals", "statistic": sh.statistic, "p": sh.pvalue},
        {"test": "levene_mean_16_cells", "statistic": lev_mean.statistic, "p": lev_mean.pvalue},
        {"test": "levene_median_16_cells", "statistic": lev_med.statistic, "p": lev_med.pvalue},
    ])
    assumptions["holds_0_05"] = assumptions["p"] >= ALPHA
    assumptions.to_csv(analysis_dir / "anova_assumptions.csv", index=False)
    print("\nSupuestos:\n", assumptions.to_string(index=False))

    inter = full[full["term"].str.contains(":")]
    if (inter["p"] >= ALPHA).any():
        main_fx, _ = _anova_table(df, "acc ~ C(arch) + C(color) + C(size)")
        main_fx.to_csv(analysis_dir / "anova_main_effects.csv", index=False)
        print("\nModelo de efectos principales (tipo II):\n", main_fx.to_string(index=False))

    # 2. Tukey HSD entre arquitecturas
    tk = pairwise_tukeyhsd(df["acc"], df["arch"], alpha=ALPHA)
    tukey = pd.DataFrame(tk.summary().data[1:], columns=tk.summary().data[0])
    tukey = tukey.rename(columns={"group1": "arch_a", "group2": "arch_b",
                                  "meandiff": "mean_diff_b_minus_a_pp",
                                  "p-adj": "p_adj", "lower": "ci95_low_pp",
                                  "upper": "ci95_high_pp", "reject": "significant_0_05"})
    tukey["p_adj"] = tk.pvalues  # sin redondear (la tabla de Tukey lo redondea a 4 decimales)
    tukey.to_csv(analysis_dir / "tukey_architecture.csv", index=False)
    print("\nTukey HSD (meandiff = arch_b - arch_a):\n", tukey.to_string(index=False))

    # 3. Pares que difieren en un solo factor
    arch, color = _pair_tables(analysis_dir)
    arch.to_csv(analysis_dir / "pairs_architecture_only.csv", index=False)
    color.to_csv(analysis_dir / "pairs_color_only.csv", index=False)
    for name, t in (("la arquitectura", arch), ("el color", color)):
        print(f"\nPares que difieren sólo en {name}: {len(t)}; significativos por McNemar "
              f"{int(t['sig_mcnemar_0_05'].sum())}, por Welch {int(t['sig_welch_0_05'].sum())}")
        print(t.to_string(index=False))


if __name__ == "__main__":
    main()
