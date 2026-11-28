#!/usr/bin/env python3
"""Esquema de la validación cruzada dejando afuera un vidrio positivo (sección 4.4.3).

Dibuja un diagrama fijo; no lee resultados. Los vidrios, la rotación del vidrio
de validación y la cantidad de pliegues son los que quedaron en
results/clasificacion/binary_loo_cv/<taxón>/fold_plan.json y val_policy.json, y
siguen la lógica de clasificacion/experiments/binary_loo_cv.py:

  (a) rotación del vidrio positivo de test en Lotus (4 vidrios); el vidrio de
      early stopping es sorted(vidrios de entrenamiento)[fold_idx % n];
  (b) corte por imágenes cuando queda un solo vidrio positivo de entrenamiento
      (Helianthus, 2 vidrios; Config.TEST_SPLIT_RATIO = 0,2);
  (c) cómo se muestrea REST balanceado para entrenamiento, validación y test.

Uso:
  python clasificacion/analysis/loo_cv_diagram.py \
      [--out results/clasificacion/binary_loo_cv/analysis/figures/fig07_loo_cv_esquema.png]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch, Rectangle  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    REPO_ROOT / "results/clasificacion/binary_loo_cv/analysis/figures/fig07_loo_cv_esquema.png"
)

C_TEST = "#E08A3C"
C_VAL = "#8C6BB8"
C_TRAIN = "#4A83C4"
C_REST = "#9A9A9A"
C_EDGE = "#333333"
VAL_FRACTION = 0.2

# (vidrio de test, vidrio de early stopping) por pliegue, según los val_policy.json
LOTUS_GLASSES = ["185", "20", "229", "242"]
LOTUS_FOLDS = [("185", "20"), ("20", "229"), ("229", "242"), ("242", "185")]
HELIANTHUS_GLASSES = ["266", "299"]
FOLDS_PER_TAXON = [
    ("Echium", 5), ("Helianthus", 2), ("Lotus", 4), ("Scutia", 3), ("Trifolium", 10),
]


def cell(ax, x, y, w, h, color, text="", text_color="white"):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor=C_EDGE, lw=0.8))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
                fontsize=8.5, color=text_color)


def box(ax, x, y, w, h, text, face="#F2F2F2", fontsize=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                facecolor=face, edgecolor=C_EDGE, lw=0.9))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
            linespacing=1.35)


def arrow(ax, p0, p1, **kw):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=12,
                                 color=C_EDGE, lw=1.0, **kw))


def panel_title(ax, x, y, text):
    ax.text(x, y, text, ha="left", va="bottom", fontsize=10.5, fontweight="bold")


def draw_rotation(ax, x0, y_top):
    """(a) Lotus: una fila por pliegue y una columna por vidrio positivo."""
    cw, ch, gap = 1.7, 0.55, 0.12
    panel_title(ax, x0, y_top + 0.55,
                "(a) Rotación del vidrio positivo retenido (ejemplo: Lotus, 4 vidrios)")
    for j, g in enumerate(LOTUS_GLASSES):
        ax.text(x0 + 1.1 + j * (cw + gap) + cw / 2, y_top + 0.12, f"vidrio {g}",
                ha="center", va="bottom", fontsize=8.5)
    for i, (test_g, val_g) in enumerate(LOTUS_FOLDS):
        y = y_top - (i + 1) * (ch + gap)
        ax.text(x0 + 0.95, y + ch / 2, f"fold {i + 1}", ha="right", va="center", fontsize=9)
        for j, g in enumerate(LOTUS_GLASSES):
            x = x0 + 1.1 + j * (cw + gap)
            if g == test_g:
                cell(ax, x, y, cw, ch, C_TEST, "test")
            elif g == val_g:
                cell(ax, x, y, cw, ch, C_VAL, "validación")
            else:
                cell(ax, x, y, cw, ch, C_TRAIN, "entrenamiento")
        x_end = x0 + 1.1 + len(LOTUS_GLASSES) * (cw + gap)
        arrow(ax, (x_end, y + ch / 2), (x_end + 0.45, y + ch / 2))
        ax.text(x_end + 0.55, y + ch / 2, f"métricas del fold {i + 1}",
                ha="left", va="center", fontsize=8.5)


def draw_fallback(ax, x0, y_top):
    """(b) Helianthus: el único vidrio positivo de entrenamiento se corta por imágenes."""
    cw, ch, gap = 1.6, 0.55, 0.12
    panel_title(ax, x0, y_top + 0.55,
                "(b) Un solo vidrio positivo de entrenamiento (Helianthus, 2 vidrios)")
    for j, g in enumerate(HELIANTHUS_GLASSES):
        ax.text(x0 + 1.1 + j * (cw + gap) + cw / 2, y_top + 0.12, f"vidrio {g}",
                ha="center", va="bottom", fontsize=8.5)
    for i, test_g in enumerate(HELIANTHUS_GLASSES):
        y = y_top - (i + 1) * (ch + gap)
        ax.text(x0 + 0.95, y + ch / 2, f"fold {i + 1}", ha="right", va="center", fontsize=9)
        for j, g in enumerate(HELIANTHUS_GLASSES):
            x = x0 + 1.1 + j * (cw + gap)
            if g == test_g:
                cell(ax, x, y, cw, ch, C_TEST, "test")
            else:
                w_tr = cw * (1 - VAL_FRACTION)
                cell(ax, x, y, w_tr, ch, C_TRAIN, "entren.")
                cell(ax, x + w_tr, y, cw - w_tr, ch, C_VAL, "val")
    y_note = y_top - 2 * (ch + gap) - 0.2
    ax.text(x0 + 1.1, y_note,
            "Sin un segundo vidrio para validar, el vidrio de entrenamiento\n"
            "se divide por grano (80 % entrenamiento, 20 % validación,\n"
            "estratificado). Ésta es la única excepción a la validación por vidrio.",
            ha="left", va="top", fontsize=8.5, linespacing=1.35)


def draw_rest(ax, x0, y_top):
    """(c) REST balanceado: muestras 1:1 independientes para entrenamiento y test."""
    panel_title(ax, x0, y_top + 0.15,
                "(c) Construcción del RESTO en cada fold (clase negativa, 1:1)")
    y_mid = y_top - 1.55
    box(ax, x0, y_mid - 0.65, 3.6, 1.3,
        "Granos no positivos\nde todas las demás clases\n"
        "(de cualquier vidrio salvo el\npositivo retenido)", face="#E6E6E6")

    bx = x0 + 5.1
    box(ax, bx, y_mid + 0.3, 5.5, 0.95,
        "RESTO de entrenamiento\ntantos granos como positivos de entrenamiento,\n"
        "repartidas por igual entre clases", fontsize=8.5)
    box(ax, bx, y_mid - 1.25, 5.5, 0.95,
        "RESTO de test\ntantos granos como positivos\ndel vidrio retenido",
        fontsize=8.5)
    arrow(ax, (x0 + 3.6, y_mid + 0.15), (bx, y_mid + 0.77))
    arrow(ax, (x0 + 3.6, y_mid - 0.15), (bx, y_mid - 0.77))

    vx = bx + 6.3
    box(ax, vx, y_mid + 0.3, 4.6, 0.95,
        "RESTO de validación\nvidrios no positivos completos, en igual\n"
        "número que los positivos de validación", fontsize=8.5)
    arrow(ax, (bx + 5.5, y_mid + 0.77), (vx, y_mid + 0.77))

    ax.text(vx, y_mid - 0.78,
            "Los dos muestreos son independientes: un mismo\n"
            "vidrio no positivo, e incluso un mismo grano,\n"
            "puede quedar en el RESTO de entrenamiento y en el\n"
            "de test. La validación cruzada pone a prueba la\n"
            "generalización de la clase positiva, no la del RESTO.",
            ha="left", va="center", fontsize=8.5, linespacing=1.35)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()

    fig, ax = plt.subplots(figsize=(14, 6.4))
    ax.set_xlim(0, 19)
    ax.set_ylim(1.4, 10.1)
    ax.axis("off")

    draw_rotation(ax, x0=0.2, y_top=9.0)
    draw_fallback(ax, x0=12.0, y_top=9.0)
    draw_rest(ax, x0=0.2, y_top=5.35)

    handles = [
        Patch(facecolor=C_TEST, edgecolor=C_EDGE, label="test: vidrio positivo retenido"),
        Patch(facecolor=C_VAL, edgecolor=C_EDGE, label="validación (early stopping)"),
        Patch(facecolor=C_TRAIN, edgecolor=C_EDGE, label="entrenamiento"),
    ]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(16.4, 5.2), bbox_transform=ax.transData,
              frameon=False, fontsize=9)

    folds = ", ".join(f"{t} {n}" for t, n in FOLDS_PER_TAXON)
    total = sum(n for _, n in FOLDS_PER_TAXON)
    ax.text(0.2, 1.75,
            f"Semilla fija (42) en todos los folds; la variabilidad se reporta entre folds. "
            f"{total} folds en total, uno por vidrio positivo: {folds}.",
            ha="left", va="center", fontsize=9.5)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200, bbox_inches="tight")
    print(f"Escrito {args.out}")


if __name__ == "__main__":
    main()
