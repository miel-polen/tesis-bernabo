"""Matriz de confusión de 30 clases de DenseNet-121 en gris sin tamaño, sumando 5 semillas.

Suma las matrices de conteos de test de las 5 corridas (82395 decisiones) y las
normaliza por fila: cada fila suma 100 % y la diagonal es el recall de la clase.
Las clases se ordenan por familia y especie (como la tabla 3.3) y se rotulan con
`_short_class` de 12 caracteres (los de la figura de recall por clase).

Las corridas se entrenaron cuando el diccionario asignaba Dicliptera squarrosa a
Lamiaceae; aquí se usa la familia vigente, Acanthaceae.

Uso:
    python -m clasificacion.analysis.confusion_30class
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize

from clasificacion.analysis.report_figures import _short_class

RUNS = Path("results/clasificacion/main_factorial")
CONFIG = "densenet121_gray_nosize_split_v4_*"
SEEDS = (42, 123, 777, 2026, 9999)
OUT_FIG = Path("results/clasificacion/figures")
OUT_TAB = Path("results/clasificacion/main_factorial/analysis/confusion_30class")
STEM = "confusion_30clases_densenet121_gris"
RENAME = {"Lamiaceae_Dicliptera squarrosa": "Acanthaceae_Dicliptera squarrosa"}
ANNOT_MIN = 5.0


def load_predictions() -> pd.DataFrame:
    frames = []
    for seed in SEEDS:
        runs = sorted((RUNS / f"seed_{seed}").glob(CONFIG))
        if len(runs) != 1:
            raise SystemExit(f"seed {seed}: se esperaba 1 corrida, hay {len(runs)}")
        df = pd.read_csv(runs[0] / "test_predictions.csv", usecols=["true_label", "pred_label"])
        frames.append(df.assign(seed=seed))
    df = pd.concat(frames, ignore_index=True).replace(RENAME)
    return df


def confusion(df: pd.DataFrame) -> pd.DataFrame:
    classes = sorted(set(df.true_label) | set(df.pred_label),
                     key=lambda c: tuple(c.split("_", 1)))
    counts = pd.crosstab(df.true_label, df.pred_label).reindex(
        index=classes, columns=classes, fill_value=0)
    counts.index.name, counts.columns.name = "clase_real", "clase_predicha"
    return counts


def top_confusions(pct: pd.DataFrame, counts: pd.DataFrame, k: int = 10) -> pd.DataFrame:
    rows = []
    for real in pct.index:
        for pred in pct.columns:
            if real != pred and counts.at[real, pred] > 0:
                rows.append({"clase_real": real, "clase_predicha": pred,
                             "pct_fila": pct.at[real, pred], "n": counts.at[real, pred],
                             "n_fila": counts.loc[real].sum(),
                             "misma_familia": real.split("_")[0] == pred.split("_")[0]})
    return pd.DataFrame(rows).sort_values("pct_fila", ascending=False).head(k)


def plot(pct: pd.DataFrame, out_stem: Path) -> None:
    labels = [_short_class(c) for c in pct.index]
    fams = [c.split("_")[0] for c in pct.index]
    bounds = [i for i in range(1, len(fams)) if fams[i] != fams[i - 1]]
    cmap, norm = plt.get_cmap("Blues"), Normalize(0, 100)
    m = pct.to_numpy()
    n = len(labels)

    rc = {"font.family": "Liberation Sans", "font.size": 7, "pdf.fonttype": 42}
    with plt.rc_context(rc):
        fig, ax = plt.subplots(figsize=(6.3, 6.0))  # 16 cm de ancho
        im = ax.imshow(m, cmap=cmap, norm=norm, interpolation="nearest")
        for b in bounds:
            ax.axhline(b - 0.5, color="#555555", lw=0.4)
            ax.axvline(b - 0.5, color="#555555", lw=0.4)
        for i in range(n):
            for j in range(n):
                v = m[i, j]
                if v >= ANNOT_MIN or i == j:  # la diagonal (recall) siempre
                    r, g, b_, _ = cmap(norm(v))
                    dark = 0.299 * r + 0.587 * g + 0.114 * b_ < 0.5
                    ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=5,
                            color="white" if dark else "#1a1a1a")
        ax.set_xticks(range(n), labels, rotation=90, fontsize=6)
        ax.set_yticks(range(n), labels, fontsize=6)
        ax.tick_params(length=0, pad=2)
        ax.set_xlabel("Clase predicha", fontsize=8)
        ax.set_ylabel("Clase real", fontsize=8)
        for s in ax.spines.values():
            s.set_linewidth(0.5)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("% de los granos de la clase real", fontsize=7)
        cb.ax.tick_params(labelsize=6, width=0.5)
        cb.outline.set_linewidth(0.5)
        fig.tight_layout()
        fig.savefig(out_stem.with_suffix(".png"), dpi=300)
        fig.savefig(out_stem.with_suffix(".pdf"))
        plt.close(fig)


def main() -> None:
    df = load_predictions()
    counts = confusion(df)
    total = int(counts.to_numpy().sum())
    if total != 82395:
        raise SystemExit(f"se esperaban 82395 decisiones, hay {total}")
    pct = 100 * counts.div(counts.sum(axis=1), axis=0)

    OUT_FIG.mkdir(parents=True, exist_ok=True)
    OUT_TAB.mkdir(parents=True, exist_ok=True)
    counts.to_csv(OUT_TAB / f"{STEM}_conteos.csv")
    pct.round(4).to_csv(OUT_TAB / f"{STEM}_pct_fila.csv")
    top = top_confusions(pct, counts)
    top.to_csv(OUT_TAB / f"{STEM}_top10_fuera_diagonal.csv", index=False)
    plot(pct, OUT_FIG / STEM)

    print("decisiones:", total, " accuracy:", round(100 * np.trace(counts) / total, 2))
    print("recall (diagonal):")
    print(pd.Series(np.diag(pct), index=pct.index).round(2).to_string())
    print(top.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
