"""Tabla de las 120 comparaciones por pares entre las 16 configuraciones de 30 clases.

No recalcula los tests: une los resultados ya guardados por `paired_significance.py`
(McNemar sobre el voto mayoritario por grano) y por `aggregate_5_seeds.py` (t de
Welch sobre el test_acc de 5 semillas), ambos con FDR de Benjamini-Hochberg sobre
las 120 parejas. Δ es la diferencia de medias de test_acc de `ranking_report.csv`
(tabla 4.2), con A la configuración de mejor rank.

Uso:
    python -m clasificacion.analysis.pairwise_table_120
"""
from pathlib import Path

import numpy as np
import pandas as pd

DIR = Path("results/clasificacion/main_factorial/analysis")
ARCH = {"resnet50": "ResNet-50", "densenet121": "DenseNet-121",
        "efficientnet_b0": "EfficientNet-B0", "mobilenet_v3_large": "MobileNetV3-L"}


def _key(model, gray, size) -> str:
    return f"{model}|{bool(gray)}|{bool(size)}"


def _key_from_label(label: str) -> str:
    p = label.split("|")
    return _key(p[0], p[1] == "gray=True", p[2] == "size=True")


def _name(model, gray, size) -> str:
    return f"{ARCH[model]} {'gris' if gray else 'RGB'} {'con' if size else 'sin'} tamaño"


_SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def fmt_p(p: float) -> str:
    """Dos cifras significativas, como en las tablas 4.16 y 4.17 de la tesis."""
    if p < 0.001:
        m, e = f"{p:.1e}".split("e")
        return f"{m.replace('.', ',')}·10{str(int(e)).translate(_SUP)}"
    return f"{float(f'{p:.2g}'):.{max(2, 1 - int(np.floor(np.log10(p))))}f}".replace(".", ",")


def build() -> pd.DataFrame:
    rk = pd.read_csv(DIR / "ranking_report.csv")
    rk["key"] = [_key(m, g, s) for m, g, s in zip(rk.model, rk.grayscale, rk.use_pollen_size)]
    rk["name"] = [_name(m, g, s) for m, g, s in zip(rk.model, rk.grayscale, rk.use_pollen_size)]
    info = rk.set_index("key")[["rank", "name", "test_acc_mean"]]

    mc = pd.read_csv(DIR / "pairwise_mcnemar_test_acc.csv")
    mc["pair"] = [frozenset((_key_from_label(a), _key_from_label(b)))
                  for a, b in zip(mc.a_label, mc.b_label)]
    we = pd.read_csv(DIR / "pairwise_significance_test_acc.csv")
    we["pair"] = [frozenset((_key(m1, g1, s1), _key(m2, g2, s2))) for m1, g1, s1, m2, g2, s2 in
                  zip(we.a_model, we.a_grayscale, we.a_use_pollen_size,
                      we.b_model, we.b_grayscale, we.b_use_pollen_size)]
    assert mc.pair.nunique() == we.pair.nunique() == 120

    welch = {r.pair: r for r in we.itertuples()}
    rows = []
    for m in mc.itertuples():
        a, b = sorted(m.pair, key=lambda k: info.at[k, "rank"])
        w = welch[m.pair]
        rows.append({
            "rank_A": int(info.at[a, "rank"]), "config_A": info.at[a, "name"],
            "rank_B": int(info.at[b, "rank"]), "config_B": info.at[b, "name"],
            "delta_acc_pp": 100 * (info.at[a, "test_acc_mean"] - info.at[b, "test_acc_mean"]),
            "p_fdr_mcnemar": m.p_value_fdr_bh, "sig_mcnemar": bool(m.p_value_fdr_bh < 0.05),
            "p_fdr_welch": w.p_value_fdr_bh, "sig_welch": bool(w.p_value_fdr_bh < 0.05),
        })
    out = pd.DataFrame(rows).sort_values(["delta_acc_pp", "rank_A", "rank_B"],
                                         ascending=[False, True, True]).reset_index(drop=True)
    return out


def main() -> None:
    out = build()
    n_mc, n_we = int(out.sig_mcnemar.sum()), int(out.sig_welch.sum())
    print(f"significativas: McNemar {n_mc}/120, Welch {n_we}/120")
    if (n_mc, n_we) != (90, 54):
        raise SystemExit("no coincide con la tesis (90 y 54)")
    out.to_csv(DIR / "pairwise_120_mcnemar_welch.csv", index=False)

    lines = ["| # | A (rank) | B (rank) | Δ acc (pp) | *p* FDR McNemar | Sig. | *p* FDR Welch | Sig. |",
             "| -: | --- | --- | -: | -: | :-: | -: | :-: |"]
    for i, r in out.iterrows():
        lines.append(
            f"| {i + 1} | {r.config_A} ({r.rank_A}) | {r.config_B} ({r.rank_B}) | "
            f"+{r.delta_acc_pp:.2f}".replace(".", ",") + " | "
            f"{fmt_p(r.p_fdr_mcnemar)} | {'Sí' if r.sig_mcnemar else 'No'} | "
            f"{fmt_p(r.p_fdr_welch)} | {'Sí' if r.sig_welch else 'No'} |")
    (DIR / "pairwise_120_mcnemar_welch.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
