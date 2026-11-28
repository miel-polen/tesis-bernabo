#!/usr/bin/env python3
"""Figuras 4.1 a 4.6 de la tesis, a partir de los resultados del factorial.

Las carpetas de las corridas se buscan por <modelo>_<gray|rgb>_<size|nosize>_,
los límites de los ejes salen de los datos con un margen y las figuras se
guardan en <base>/analysis/figures/, junto a los CSV de los que salen.

Entradas (las generan los otros scripts de clasificacion.analysis):
  all_seeds_results.csv, analysis/summary_by_config.csv, analysis/ranking_report.csv,
  analysis/per_class_recall_by_config.csv, analysis/worst_classes_summary.csv

Uso:
  python -m clasificacion.analysis.report_figures --base-output-dir results/clasificacion/main_factorial
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]

MODEL_ORDER = ["densenet121", "efficientnet_b0", "resnet50", "mobilenet_v3_large"]


def _config_label(row: pd.Series) -> str:
    g = "gray" if row["grayscale"] else "rgb"
    s = "+size" if row["use_pollen_size"] else ""
    return f"{row['model']}\n{g}{s}"


def _short_class(name: str, width: int = 12) -> str:
    if "_" in name:
        fam, sp = name.split("_", 1)
        return f"{fam[:3]}.{sp[:width]}"
    return name[: width + 4]


def _limits(values, margin: float = 0.08) -> tuple[float, float]:
    """Rango del eje que cubre values, con un margen proporcional a cada lado."""
    lo, hi = float(np.min(values)), float(np.max(values))
    span = hi - lo if hi > lo else max(abs(hi), 1.0)
    return lo - margin * span, hi + margin * span


def plot_test_acc_by_config(summary_df: pd.DataFrame, out_path: Path, xmin: float | None = None):
    """Ranking de las 16 configuraciones.

    El eje x no empieza en 0; si no, no se verían los ~4 pp que separan a las
    configuraciones. El rótulo del eje lo aclara, porque un eje cortado exagera
    las diferencias de largo entre barras. Con --acc-xmin 0 empieza en cero.
    """
    summary = summary_df.sort_values("test_acc_mean", ascending=True).copy()
    summary["label"] = summary.apply(_config_label, axis=1)
    mean = summary["test_acc_mean"] * 100
    std = summary["test_acc_std"] * 100
    y = np.arange(len(summary))

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(y, mean, xerr=std, color="steelblue", alpha=0.85, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(summary["label"], fontsize=8)
    ax.set_title(
        f"Exactitud en testeo por configuración (media ± DE, n={int(summary['n'].max())} semillas)"
    )
    # redondeo hacia afuera, a porcentajes enteros
    lo = float(np.floor((mean - std).min())) if xmin is None else xmin
    hi = float(np.ceil((mean + std).max()))
    ax.set_xlim(lo, hi)
    ax.set_xlabel(
        "Exactitud en testeo (%)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_factor_effects(all_df: pd.DataFrame, out_path: Path):
    df = all_df.copy()
    df["color_mode"] = df["grayscale"].map({True: "Grayscale", False: "RGB"})
    df["test_acc_pct"] = df["test_acc"] * 100  # en porcentaje, como el resto de las figuras
    order_models = [m for m in MODEL_ORDER if m in set(df["model"])]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sns.boxplot(
        data=df, x="model", y="test_acc_pct", order=order_models,
        hue="model", hue_order=order_models, palette="Set2", legend=False, ax=axes[0],
    )
    axes[0].set_ylabel("Exactitud en testeo (%)")
    axes[0].set_xlabel("Modelo")
    axes[0].set_title("Efecto del modelo")
    axes[0].tick_params(axis="x", rotation=20)

    sns.boxplot(
        data=df, x="color_mode", y="test_acc_pct", order=["Grayscale", "RGB"],
        hue="color_mode", hue_order=["Grayscale", "RGB"], palette="pastel",
        legend=False, ax=axes[1],
    )
    axes[1].set_ylabel("Exactitud en testeo (%)")
    axes[1].set_xlabel("Modo de color")
    axes[1].set_title("Efecto grayscale vs RGB")

    fig.suptitle(f"Distribución de exactitud en testeo ({len(df)} corridas)", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


MODEL_SHORT = {
    "densenet121": "DN121",
    "efficientnet_b0": "EffB0",
    "resnet50": "RN50",
    "mobilenet_v3_large": "MNv3",
}

# Paleta Okabe-Ito, apta para daltónicos. El modo gris no se dibuja en gris para
# que no se confunda con la grilla.
COLOR_MODE_COLORS = {True: "#0072B2", False: "#E69F00"}  # gris / RGB
SIZE_MARKERS = {False: "o", True: "s"}                    # sin tamaño / con tamaño


def _spread_positions(values, min_gap: float) -> np.ndarray:
    """Separa las posiciones de los rótulos al menos min_gap, sin mover su centro."""
    order = np.argsort(values)
    pos = np.asarray(values, dtype=float)[order].copy()
    for i in range(1, len(pos)):
        pos[i] = max(pos[i], pos[i - 1] + min_gap)
    pos += np.mean(np.asarray(values)[order]) - pos.mean()
    out = np.empty_like(pos)
    out[order] = pos
    return out


def plot_val_test_gap(summary_df: pd.DataFrame, out_path: Path):
    """Exactitud de validación contra test, un punto por configuración (media de semillas).

    El color indica el modo de color y la forma del marcador el metadato de
    tamaño; la arquitectura va escrita junto a cada punto. Las barras son ±1
    desvío entre semillas en cada eje. No lleva título (va en el epígrafe) ni la
    diagonal val = test, que quedaría lejos de los datos: validación da ~96-99 %
    y test ~71-76 %. Se guarda en PNG (300 dpi) y en PDF.
    """
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter

    df = summary_df.copy()
    df["x"] = df["val_acc_mean"] * 100
    df["y"] = df["test_acc_mean"] * 100
    df["xerr"] = df["val_acc_std"] * 100
    df["yerr"] = df["test_acc_std"] * 100

    rc = {"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9,
          "ytick.labelsize": 9, "legend.fontsize": 9, "legend.title_fontsize": 9}
    with plt.rc_context(rc):
        # 16 cm de ancho, el de la caja de texto en A4, para que las letras salgan en su tamaño
        fig, ax = plt.subplots(figsize=(6.3, 5.0))

        for _, r in df.iterrows():
            ax.errorbar(r["x"], r["y"], xerr=r["xerr"], yerr=r["yerr"], fmt="none",
                        ecolor=COLOR_MODE_COLORS[bool(r["grayscale"])],
                        elinewidth=0.7, alpha=0.35, capsize=0, zorder=1)
        for (gray, size), g in df.groupby(["grayscale", "use_pollen_size"]):
            ax.scatter(g["x"], g["y"], s=46, marker=SIZE_MARKERS[bool(size)],
                       color=COLOR_MODE_COLORS[bool(gray)], edgecolors="black",
                       linewidths=0.6, zorder=3)

        # Rótulos. Los puntos en gris están separados, así que cada rótulo va
        # arriba de su punto, del lado libre (GRAY_LABEL_LEFT dice cuáles van a la
        # izquierda). Los RGB están amontonados: sus rótulos van en una columna a
        # la derecha, separados entre sí y unidos al punto con una línea fina.
        ylo = float((df["y"] - df["yerr"]).min()) - 0.3
        yhi = float((df["y"] + df["yerr"]).max()) + 0.3
        min_gap = (yhi - ylo) * 0.045
        gray_label_left = {("efficientnet_b0", False), ("mobilenet_v3_large", False),
                           ("mobilenet_v3_large", True)}
        for gray, g in df.groupby("grayscale"):
            if gray:
                for _, r in g.iterrows():
                    left = (r["model"], bool(r["use_pollen_size"])) in gray_label_left
                    ax.annotate(
                        MODEL_SHORT.get(r["model"], r["model"]), xy=(r["x"], r["y"]),
                        xytext=(-5 if left else 5, 5), textcoords="offset points",
                        ha="right" if left else "left", va="bottom", fontsize=9,
                        zorder=4,
                    )
                continue
            ly = _spread_positions(g["y"].to_numpy(), min_gap)
            lx = float(g["x"].max()) + 0.22
            for (_, r), yy in zip(g.iterrows(), ly):
                ax.annotate(
                    MODEL_SHORT.get(r["model"], r["model"]), xy=(r["x"], r["y"]),
                    xytext=(lx, yy), ha="left", va="center", fontsize=9, zorder=4,
                    arrowprops=dict(arrowstyle="-", color="0.45", lw=0.5,
                                    shrinkA=1, shrinkB=4),
                )

        xmin = float((df["x"] - df["xerr"]).min())
        xmax = float((df["x"] + df["xerr"]).max())
        ax.set_xlim(xmin - 0.4, xmax + 0.65)
        ax.set_ylim(ylo, yhi)

        comma = FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ","))
        ax.xaxis.set_major_formatter(comma)
        ax.yaxis.set_major_formatter(comma)
        ax.set_xlabel("Exactitud de validación (%)")
        ax.set_ylabel("Exactitud de test (%)")

        color_handles = [
            Line2D([], [], marker="o", linestyle="none", markersize=7,
                   markerfacecolor=COLOR_MODE_COLORS[True], markeredgecolor="black",
                   markeredgewidth=0.6, label="Gris"),
            Line2D([], [], marker="o", linestyle="none", markersize=7,
                   markerfacecolor=COLOR_MODE_COLORS[False], markeredgecolor="black",
                   markeredgewidth=0.6, label="RGB"),
        ]
        shape_handles = [
            Line2D([], [], marker=SIZE_MARKERS[False], linestyle="none", markersize=7,
                   markerfacecolor="black", markeredgecolor="black", label="Sin tamaño"),
            Line2D([], [], marker=SIZE_MARKERS[True], linestyle="none", markersize=7,
                   markerfacecolor="black", markeredgecolor="black", label="Con tamaño"),
        ]
        leg_color = ax.legend(handles=color_handles, title="Modo de color",
                              loc="upper right", bbox_to_anchor=(0.99, 0.99),
                              frameon=True, alignment="left")
        ax.add_artist(leg_color)
        ax.legend(handles=shape_handles, title="Metadato de tamaño",
                  loc="upper right", bbox_to_anchor=(0.99, 0.80),
                  frameon=True, alignment="left")

        fig.tight_layout()
        fig.savefig(out_path, dpi=300)
        fig.savefig(Path(out_path).with_suffix(".pdf"))
        plt.close(fig)


def plot_per_class_heatmap(config_df: pd.DataFrame, ranking_df: pd.DataFrame, out_path: Path):
    frames = []
    for _, row in ranking_df.head(3).iterrows():
        mask = (
            (config_df["model"] == row["model"])
            & (config_df["grayscale"] == row["grayscale"])
            & (config_df["use_pollen_size"] == row["use_pollen_size"])
        )
        sub = config_df[mask][["class_name", "recall_mean"]].set_index("class_name")
        sub.columns = [_config_label(row).replace("\n", " ")]
        frames.append(sub)
    if not frames:
        return
    mat = pd.concat(frames, axis=1).sort_index()
    mat.index = [_short_class(c) for c in mat.index]

    fig, ax = plt.subplots(figsize=(10, 14))
    sns.heatmap(
        mat * 100, annot=True, fmt=".0f", cmap="YlGnBu", vmin=0, vmax=100,
        ax=ax, cbar_kws={"label": "Recall (%)"},
    )
    n_seeds = int(config_df["n_seeds"].max())
    ax.set_title(f"Recall por clase: top 3 configuraciones (media, {n_seeds} semillas)")
    ax.set_ylabel("Clase")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_worst_classes(worst_df: pd.DataFrame, threshold: float, out_path: Path):
    if worst_df.empty:
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.text(0.5, 0.5, "Sin clases bajo umbral", ha="center", va="center")
        ax.axis("off")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return

    df = worst_df.sort_values("recall_mean").copy()
    # son pocas filas, así que los nombres van completos
    df["short"] = df["class_name"].map(lambda c: _short_class(c, width=28))
    y = np.arange(len(df))

    fig, ax = plt.subplots(figsize=(10, max(4, 0.55 * len(df))))
    ax.barh(y, df["recall_mean"] * 100, xerr=df["recall_std"] * 100,
            color="indianred", alpha=0.85, capsize=3)
    ax.set_yticks(y)
    ax.set_yticklabels(df["short"], fontsize=9)
    ax.set_xlabel("Recall en testeo (%)")
    ax.set_title(
        f"Clases con recall < {threshold * 100:.0f} % (mejor configuración global)"
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _find_run_dir(base_dir: Path, row: pd.Series, seed: int) -> Path | None:
    """Busca seed_<semilla>/<modelo>_<gray|rgb>_<size|nosize>_* para una fila del ranking."""
    seed_dir = base_dir / f"seed_{seed}"
    if not seed_dir.is_dir():
        return None
    prefix = (
        f"{row['model']}_{'gray' if row['grayscale'] else 'rgb'}_"
        f"{'size' if row['use_pollen_size'] else 'nosize'}_"
    )
    matches = sorted(d for d in seed_dir.iterdir() if d.is_dir() and d.name.startswith(prefix))
    return matches[-1] if matches else None


def plot_training_curves_best(base_dir: Path, ranking_df: pd.DataFrame, seed: int, out_path: Path):
    if ranking_df.empty:
        return
    top = ranking_df.iloc[0]
    run_dir = _find_run_dir(base_dir, top, seed)
    if run_dir is None or not (run_dir / "metrics.csv").is_file():
        print(f"Aviso: no hay metrics.csv de la mejor configuración con semilla {seed}; no se hace fig06")
        return

    m = pd.read_csv(run_dir / "metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(m["epoch"], m["train_loss"], label="Train")
    axes[0].plot(m["epoch"], m["val_loss"], label="Val")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Pérdida")
    axes[0].legend()
    axes[0].set_title("Pérdida")

    axes[1].plot(m["epoch"], m["train_acc"] * 100, label="Train")
    axes[1].plot(m["epoch"], m["val_acc"] * 100, label="Val")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Exactitud (%)")
    axes[1].legend()
    axes[1].set_title("Exactitud")

    title = _config_label(top).replace("\n", ", ") + f", semilla {seed}"
    fig.suptitle(f"Curvas de entrenamiento: {title}")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Figuras 4.1 a 4.6 de la tesis.")
    parser.add_argument(
        "--base-output-dir",
        default=str(Path("results") / "clasificacion" / "main_factorial"),
        help="Carpeta del factorial (con all_seeds_results.csv y analysis/).",
    )
    parser.add_argument(
        "--curves-seed", type=int, default=9999,
        help="Semilla de las curvas de entrenamiento de fig06.",
    )
    parser.add_argument(
        "--recall-threshold", type=float, default=0.5,
        help="Umbral con el que se armó worst_classes_summary.csv (sólo para el título).",
    )
    parser.add_argument(
        "--acc-xmin", type=float, default=None,
        help="Límite izquierdo del eje de fig01. Por defecto, el mínimo de los datos "
             "redondeado hacia abajo; con 0 el eje empieza en cero.",
    )
    args = parser.parse_args()

    base_dir = Path(args.base_output_dir).resolve()
    analysis_dir = base_dir / "analysis"
    fig_dir = analysis_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    all_df = pd.read_csv(base_dir / "all_seeds_results.csv")
    summary_df = pd.read_csv(analysis_dir / "summary_by_config.csv")
    ranking_df = pd.read_csv(analysis_dir / "ranking_report.csv")
    config_df = pd.read_csv(analysis_dir / "per_class_recall_by_config.csv")
    worst_df = pd.read_csv(analysis_dir / "worst_classes_summary.csv")

    sns.set_theme(style="whitegrid")

    plots = [
        ("fig01_test_acc_by_config.png",
         lambda p: plot_test_acc_by_config(summary_df, p, args.acc_xmin)),
        ("fig02_factor_effects.png", lambda p: plot_factor_effects(all_df, p)),
        ("fig03_val_test_gap.png", lambda p: plot_val_test_gap(summary_df, p)),
        ("fig04_per_class_recall_heatmap.png",
         lambda p: plot_per_class_heatmap(config_df, ranking_df, p)),
        ("fig05_worst_classes.png",
         lambda p: plot_worst_classes(worst_df, args.recall_threshold, p)),
        ("fig06_training_curves_best.png",
         lambda p: plot_training_curves_best(base_dir, ranking_df, args.curves_seed, p)),
    ]

    for name, fn in plots:
        out = fig_dir / name
        fn(out)
        print(f"Escrito {out}")


if __name__ == "__main__":
    main()
