#!/usr/bin/env python3
"""Esquemas del manejo de los datos en cada experimento de la tesis (acompañan a la figura 4.7).

Diagramas fijos, con el mismo estilo que loo_cv_diagram.py; no leen resultados.
Las cantidades y los vidrios son los que quedaron registrados en las corridas
(split_info.json, balance_logs y los diccionarios) y siguen el código:

  piloto       4.1    pilot_v1.py: todos los vidrios juntos, corte por imágenes 64/16/20
  factorial    4.2    data_loader._dictionary_train_val_indices (validación por imágenes)
  tamaño       4.2.6  data_loader._class_safe_grouped_split (validación por vidrios completos)
  10 clases    4.3    lo mismo que 4.2 con el diccionario de 10 clases
  agregada     4.4.1  jaiio_balance.balance_per_class en cada conjunto y validación por imágenes
  uno vs resto 4.4.2  build_binary_dataset.build_binary_problem y validación por imágenes

Uso:
  python clasificacion/analysis/protocol_diagrams.py [--only piloto,factorial,...]
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from loo_cv_diagram import (  # noqa: E402
    C_EDGE, C_TEST, C_TRAIN, C_VAL, arrow, box, cell, panel_title,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
RES = REPO_ROOT / "results/clasificacion"

C_POOL = "#A9C6E8"      # vidrio del conjunto de entrenamiento (imágenes de train y val)
C_NEG = "#9A9A9A"       # REST / Agrupae clasum
C_NEG_LIGHT = "#D9D9D9"
C_POS = "#3E9E6E"       # taxón positivo (binarios)


def new_canvas(height_units, figsize_h):
    fig, ax = plt.subplots(figsize=(14, figsize_h))
    ax.set_xlim(0, 19)
    ax.set_ylim(0, height_units)
    ax.axis("off")
    return fig, ax


def legend(ax, x, y, items, ncol=1):
    handles = [Patch(facecolor=c, edgecolor=C_EDGE, label=lbl) for c, lbl in items]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, y),
              bbox_transform=ax.transData, frameon=False, fontsize=9, ncol=ncol,
              columnspacing=1.5)


def footer(ax, y, text):
    ax.text(0.2, y, text, ha="left", va="center", fontsize=9.5, linespacing=1.4)


def save(fig, out):
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Escrito {out}")


def image_strip(ax, x, y, counts, rng, size=0.26, gap=0.04):
    """Un vidrio dibujado como una fila de cuadraditos (imágenes), con los colores mezclados según las cantidades."""
    colours = [c for c, n in counts for _ in range(n)]
    rng.shuffle(colours)
    for k, c in enumerate(colours):
        ax.add_patch(Rectangle((x + k * (size + gap), y), size, size,
                               facecolor=c, edgecolor=C_EDGE, lw=0.4))
    return x + len(colours) * (size + gap)


def glass_row(ax, x, y, colours, size=0.16, gap=0.03):
    """Una fila de vidrios completos, un cuadrado por vidrio."""
    for k, c in enumerate(colours):
        ax.add_patch(Rectangle((x + k * (size + gap), y), size, size,
                               facecolor=c, edgecolor=C_EDGE, lw=0.4))
    return x + len(colours) * (size + gap)


# 4.1 piloto
def fig_piloto(out):
    fig, ax = new_canvas(7.9, 5.6)
    rng = random.Random(3)
    panel_title(ax, 0.2, 6.75,
                "(a) Se reúnen los granos de todos los vidrios y se reparten\nal azar, sin tener en cuenta el vidrio")
    for i in range(4):
        y = 5.9 - i * 0.62
        ax.text(1.9, y + 0.13, f"vidrio {i + 1}", ha="right", va="center", fontsize=9)
        image_strip(ax, 2.1, y, [(C_TRAIN, 16), (C_VAL, 4), (C_TEST, 5)], rng)
    ax.text(2.1, 3.3,
            "Cada cuadro es un grano. El reparto ignora de qué vidrio proviene y si el\n"
            "diccionario lo asignaba a entrenamiento o a test.",
            ha="left", va="top", fontsize=8.8, linespacing=1.35)

    panel_title(ax, 11.3, 6.75, "(b) Conjuntos resultantes")
    for k, (c, lbl) in enumerate([(C_TRAIN, "Entrenamiento: 64 % de los granos"),
                                  (C_VAL, "Validación: 16 %"),
                                  (C_TEST, "Test: 20 %")]):
        y = 5.8 - k * 0.95
        ax.add_patch(Rectangle((11.3, y), 0.5, 0.5, facecolor=c, edgecolor=C_EDGE, lw=0.8))
        ax.text(12.0, y + 0.25, lbl + "\ncon granos de los cuatro vidrios",
                ha="left", va="center", fontsize=9, linespacing=1.3)
    arrow(ax, (10.0, 5.0), (11.1, 5.0))
    ax.text(11.3, 2.9,
            "Un mismo portaobjetos aporta granos a los tres conjuntos:\n"
            "el test no mide el rendimiento sobre preparaciones nuevas\n"
            "(fuga intra-vidrio, sección 2.4).",
            ha="left", va="top", fontsize=9, linespacing=1.35)
    footer(ax, 0.9,
           "4 arquitecturas en escala de grises, sin metadato de tamaño, semilla 42. "
           "Primero se separa un 20 % para test y, del resto, un 20 % para validación.")
    save(fig, out)


# 4.2 y 4.3 (mismo esquema)
def fig_por_vidrio(out, *, n_train_g, n_test_g, n_train, n_val, n_test, grid_rows,
                   grid_cols, seeds_text, title_a, extra_test_note):
    fig, ax = new_canvas(10.4, 7.2)
    rng = random.Random(7)

    panel_title(ax, 0.2, 9.75, title_a)
    size = 0.16 if n_train_g + n_test_g > 60 else 0.3
    x_end = glass_row(ax, 0.3, 8.95, [C_POOL] * n_train_g, size=size)
    ax.text(0.3, 8.75, f"{n_train_g} vidrios de entrenamiento", ha="left", va="top", fontsize=9)
    x2 = x_end + 0.5
    glass_row(ax, x2, 8.95, [C_TEST] * n_test_g, size=size)
    ax.text(x2, 8.75, f"{n_test_g} vidrios de test{extra_test_note}", ha="left", va="top",
            fontsize=9)

    panel_title(ax, 0.2, 7.55,
                "(b) Validación: 20 % de los granos de cada clase,\nelegidos al azar sin tener en cuenta el vidrio")
    for i in range(3):
        y = 6.8 - i * 0.55
        ax.text(1.9, y + 0.13, f"vidrio {i + 1}", ha="right", va="center", fontsize=9)
        image_strip(ax, 2.1, y, [(C_TRAIN, 16), (C_VAL, 4)], rng, size=0.24)
    ax.text(2.1, 5.05, "…y así en cada vidrio del pool: validación y entrenamiento "
            "comparten portaobjetos.", ha="left", va="top", fontsize=8.8)

    bx = 9.0
    box(ax, bx, 6.55, 3.0, 0.75, f"Entrenamiento\n{n_train} granos", face="#DCE8F5")
    box(ax, bx + 3.2, 6.55, 3.0, 0.75, f"Validación\n{n_val} granos", face="#E7DEF1")
    box(ax, bx + 6.4, 6.55, 3.0, 0.75, f"Test\n{n_test} granos", face="#F7E1CC")
    ax.text(bx + 7.9, 6.35, "vidrios nunca vistos", ha="center", va="top", fontsize=8.5,
            style="italic")
    arrow(ax, (7.3, 6.5), (bx - 0.1, 6.85))

    panel_title(ax, 0.2, 4.35, "(c) Configuraciones entrenadas")
    cw, ch = 2.0, 0.48
    gx, gy = 3.0, 3.55
    for j, col in enumerate(grid_cols):
        ax.text(gx + j * (cw + 0.08) + cw / 2, gy + 0.12, col, ha="center", va="bottom",
                fontsize=8.5)
    for i, row in enumerate(grid_rows):
        y = gy - (i + 1) * (ch + 0.08)
        ax.text(gx - 0.15, y + ch / 2, row, ha="right", va="center", fontsize=9)
        for j in range(len(grid_cols)):
            cell(ax, gx + j * (cw + 0.08), y, cw, ch, "#EFEFEF")
    x_after = gx + len(grid_cols) * (cw + 0.08) + 0.3
    ax.text(x_after, gy - 1.25, seeds_text, ha="left", va="center", fontsize=10,
            linespacing=1.5)

    legend(ax, 10.2, 8.45, [(C_POOL, "vidrio del pool de entrenamiento"),
                            (C_TRAIN, "grano de entrenamiento"),
                            (C_TEST, "vidrio / grano de test"),
                            (C_VAL, "grano de validación")], ncol=2)
    footer(ax, 0.45,
           "La semilla cambia la inicialización, el orden de los lotes y qué granos "
           "van a validación; los vidrios de test son los mismos en todas las corridas.")
    save(fig, out)


# 4.2.6 control del tamaño
def fig_ablacion(out):
    fig, ax = new_canvas(8.9, 6.3)
    panel_title(ax, 0.2, 8.25,
                "(a) Validación por vidrios completos, sin dejar ninguna clase sin entrenamiento")
    examples = [
        ("clase con 1 vidrio ", ["P"]),
        ("clase con 2 vidrios", ["P", "V"]),
        ("clase con 3 vidrios", ["P", "T", "V"]),
        ("clase con 4 vidrios", ["P", "V", "T", "T"]),
    ]
    cw, ch = 1.8, 0.5
    for i, (lbl, cells_) in enumerate(examples):
        y = 7.45 - i * 0.66
        ax.text(2.6, y + ch / 2, lbl, ha="right", va="center", fontsize=9)
        for j, kind in enumerate(cells_):
            x = 2.8 + j * (cw + 0.1)
            if kind == "V":
                cell(ax, x, y, cw, ch, C_VAL, "validación")
            else:
                cell(ax, x, y, cw, ch, C_TRAIN, "entrenamiento")
                if kind == "P":
                    ax.add_patch(Rectangle((x, y), cw, ch, facecolor="none",
                                           edgecolor="#9DBBE0", hatch="//", lw=0))
    ax.text(10.6, 7.55,
            "De cada clase, un vidrio elegido al azar queda siempre\n"
            "en entrenamiento (rayado). Entre los vidrios restantes se\n"
            "eligen al azar 13 (el 20 % de los 63) para validación.\n"
            "Una clase con un solo vidrio nunca pierde su entrenamiento.",
            ha="left", va="top", fontsize=9, linespacing=1.4)
    ax.text(0.2, 4.55, "Ejemplo ilustrativo: qué vidrios van a validación depende de la semilla.",
            ha="left", va="center", fontsize=8.5, style="italic")

    panel_title(ax, 0.2, 3.75, "(b) Diferencia con la validación de la sección 4.2")
    rng = random.Random(11)
    ax.text(0.3, 3.1, "Sección 4.2: granos al azar", ha="left", va="center", fontsize=9)
    image_strip(ax, 4.2, 2.97, [(C_TRAIN, 12), (C_VAL, 3)], rng, size=0.22)
    ax.text(8.9, 3.1, "el vidrio aporta a entrenamiento y a validación", ha="left",
            va="center", fontsize=8.8)
    ax.text(0.3, 2.35, "Sección 4.2.6: vidrios completos", ha="left", va="center", fontsize=9)
    image_strip(ax, 4.2, 2.22, [(C_VAL, 15)], rng, size=0.22)
    ax.text(8.9, 2.35, "el vidrio entero va a validación: el modelo nunca lo vio",
            ha="left", va="center", fontsize=8.8)

    legend(ax, 15.2, 8.45, [(C_TRAIN, "entrenamiento"), (C_VAL, "validación")])
    footer(ax, 1.05,
           "DenseNet-121 en escala de grises, con y sin metadato de tamaño, × 3 semillas "
           "(42, 123, 2026) = 6 entrenamientos. La semilla cambia qué vidrios van a validación\n"
           "(entre 6790 y 11690 granos); el test son siempre los mismos 31 vidrios "
           "(16479 granos).")
    save(fig, out)


# 4.4.1 binaria agregada
def fig_agregada(out):
    fig, ax = new_canvas(10.6, 7.3)
    taxa = ["Echium plantagineum", "Cirsium vulgare", "Helianthus annus",
            "Solidago chilensis", "Acicarpha tribuloides", "Lotus", "Trifolium pratense",
            "Ligustrum lucidum", "Scutia buxifolia", "Salix"]
    panel_title(ax, 0.2, 9.95,
                "(a) Reetiquetado del subconjunto de interés (ejemplo: Echium como positivo)")
    for i, t in enumerate(taxa):
        col, row = i % 5, i // 5
        x, y = 0.3 + col * 2.5, 9.05 - row * 0.62
        face = C_POS if i == 0 else C_NEG_LIGHT
        cell(ax, x, y, 2.42, 0.48, face, t, text_color="white" if i == 0 else "black")
    ax.text(13.0, 9.0,
            "El taxón positivo (verde) conserva su etiqueta.\n"
            "Los otros nueve (gris) se fusionan en una única\n"
            "clase negativa, Agrupae Clasum.",
            ha="left", va="center", fontsize=9, linespacing=1.4)

    panel_title(ax, 0.2, 7.55,
                "(b) Balanceo por separado en entrenamiento y en test (granos, a escala)")
    scale = 7.2 / 14395
    rows = [
        ("entrenamiento", 6.65, 5146, 5146, "4 vidrios: 5146 granos, todos"),
        ("", 6.05, 14395, 5146,
         "21 vidrios: 14395 granos disponibles, se usan 5146 (hasta 267 por vidrio)"),
        ("test", 5.1, 1079, 1079, "1 vidrio: 1079 granos, todos"),
        ("", 4.5, 5514, 1079, "9 vidrios: 5514 granos disponibles, se usan 1079"),
    ]
    for k, (lbl, y, avail, used, note) in enumerate(rows):
        pos = k % 2 == 0
        if lbl:
            ax.text(2.1, y - 0.05, lbl, ha="right", va="center", fontsize=9.5)
        ax.add_patch(Rectangle((2.3, y - 0.22), avail * scale, 0.44,
                               facecolor=C_POS if pos else C_NEG_LIGHT,
                               edgecolor=C_EDGE, lw=0.6))
        if not pos:
            ax.add_patch(Rectangle((2.3, y - 0.22), used * scale, 0.44,
                                   facecolor=C_NEG, edgecolor=C_EDGE, lw=0.6))
        ax.text(2.3 + max(avail * scale, 1.0) + 0.25, y, note, ha="left", va="center",
                fontsize=8.8)
    ax.text(2.3, 3.95,
            "La clase mayoritaria se recorta hasta igualar al positivo, repartiendo el recorte "
            "de forma uniforme entre sus vidrios; el positivo se conserva íntegro.",
            ha="left", va="center", fontsize=8.8)

    panel_title(ax, 0.2, 3.2, "(c) Validación")
    rng = random.Random(5)
    image_strip(ax, 2.3, 2.45, [(C_TRAIN, 16), (C_VAL, 4)], rng, size=0.24)
    ax.text(8.5, 2.58,
            "20 % de los granos de cada clase del entrenamiento ya balanceado,\n"
            "elegidos al azar sin tener en cuenta el vidrio\n"
            "(ejemplo Echium: 8233 de entrenamiento y 2059 de validación)",
            ha="left", va="center", fontsize=8.8, linespacing=1.35)

    legend(ax, 2.1, 7.45, [(C_POS, "positivo"), (C_NEG, "Agrupae Clasum usado"),
                           (C_NEG_LIGHT, "Agrupae Clasum descartado"),
                           (C_TRAIN, "entrenamiento"), (C_VAL, "validación")], ncol=5)
    footer(ax, 1.25,
           "5 taxones positivos (Echium, Helianthus, Lotus, Scutia, Trifolium pratense) × "
           "4 arquitecturas × 2 modos de color, sin metadato de tamaño,\nsemilla 42 = "
           "40 entrenamientos. Los vidrios de entrenamiento y de test son los del "
           "diccionario del conjunto de interés (sección 3.1.4).")
    save(fig, out)


# 4.4.2 uno contra el resto
def fig_one_vs_rest(out):
    fig, ax = new_canvas(9.8, 6.8)
    panel_title(ax, 0.2, 9.15,
                "(a) Partición fija del diccionario principal (ejemplo: Lotus)")
    labels = [("vidrio 20", C_POOL), ("vidrio 229", C_POOL), ("vidrio 242", C_POOL),
              ("vidrio 185", C_TEST)]
    for j, (lbl, c) in enumerate(labels):
        cell(ax, 2.4 + j * 1.55, 8.2, 1.45, 0.5, c, lbl,
             text_color="black" if c == C_POOL else "white")
    ax.text(2.2, 8.45, "Lotus", ha="right", va="center", fontsize=9.5, style="italic")
    ax.text(2.4, 7.95, "entrenamiento", ha="left", va="top", fontsize=8.5)
    ax.text(2.4 + 3 * 1.55, 7.95, "test", ha="left", va="top", fontsize=8.5)
    ax.text(2.2, 7.15, "otras 29\nclases", ha="right", va="center", fontsize=9,
            linespacing=1.2)
    glass_row(ax, 2.4, 7.0, [C_NEG_LIGHT] * 60, size=0.13, gap=0.02)
    glass_row(ax, 12.0, 7.0, [C_NEG] * 30, size=0.13, gap=0.02)
    ax.text(2.4, 6.75, "sus 60 vidrios de entrenamiento", ha="left", va="top", fontsize=8.5)
    ax.text(12.0, 6.75, "sus 30 vidrios de test", ha="left", va="top", fontsize=8.5)

    panel_title(ax, 0.2, 5.75, "(b) Construcción del RESTO (1:1, por partición)")
    box(ax, 0.3, 4.35, 5.6, 1.0,
        "RESTO de entrenamiento\ntantos granos como positivos (1905),\n"
        "sólo de vidrios de entrenamiento", fontsize=8.5)
    box(ax, 6.5, 4.35, 5.0, 1.0,
        "RESTO de test\ntantos granos como positivos (521),\nsólo de vidrios de test",
        fontsize=8.5)
    ax.text(12.1, 4.85,
            "En ambos casos los granos se reparten por igual\n"
            "entre las demás clases. A diferencia de la sección 4.4.3,\n"
            "entrenamiento y test no comparten ningún vidrio.",
            ha="left", va="center", fontsize=8.8, linespacing=1.35)

    panel_title(ax, 0.2, 3.5, "(c) Validación")
    rng = random.Random(9)
    image_strip(ax, 2.3, 2.75, [(C_TRAIN, 16), (C_VAL, 4)], rng, size=0.24)
    ax.text(8.5, 2.88,
            "20 % de los granos de cada clase (positivo y RESTO de entrenamiento),\n"
            "elegidos al azar sin tener en cuenta el vidrio",
            ha="left", va="center", fontsize=8.8, linespacing=1.35)

    legend(ax, 14.0, 9.45, [(C_POOL, "vidrio positivo de entrenamiento"),
                            (C_TEST, "vidrio positivo de test"),
                            (C_NEG_LIGHT, "vidrio de RESTO, entrenamiento"),
                            (C_NEG, "vidrio de RESTO, test"),
                            (C_TRAIN, "grano de entrenamiento"),
                            (C_VAL, "grano de validación")])
    footer(ax, 1.35,
           "DenseNet-121 en escala de grises sin metadato de tamaño; 5 taxones × 5 semillas = "
           "25 entrenamientos. La semilla cambia el muestreo del RESTO,\nqué granos van a "
           "validación y la optimización; el vidrio positivo de test es siempre el mismo.")
    save(fig, out)


FIGURES = {
    "piloto": lambda: fig_piloto(RES / "pilot_v1/analysis/figures/esquema_piloto.png"),
    "factorial": lambda: fig_por_vidrio(
        RES / "main_factorial/analysis/figures/esquema_factorial.png",
        n_train_g=63, n_test_g=31, n_train="31887", n_val="7972", n_test="16479",
        grid_rows=["ResNet-50", "DenseNet-121", "EfficientNet-B0", "MobileNetV3-L"],
        grid_cols=["gris, sin tamaño", "gris, con tamaño", "RGB, sin tamaño",
                   "RGB, con tamaño"],
        seeds_text="× 5 semillas\n(42, 123, 2026, 777, 9999)\n= 80 entrenamientos",
        title_a="(a) Partición por vidrio, fijada en el diccionario (30 clases)",
        extra_test_note=""),
    "ablacion": lambda: fig_ablacion(
        RES / "size_ablation/analysis/figures/esquema_ablacion_tamano.png"),
    "10clases": lambda: fig_por_vidrio(
        RES / "reduced_10class/analysis/figures/esquema_10_clases.png",
        n_train_g=25, n_test_g=10, n_train="15632", n_val="3909", n_test="6593",
        grid_rows=["ResNet-50", "DenseNet-121", "EfficientNet-B0", "MobileNetV3-L"],
        grid_cols=["gris, sin tamaño", "RGB, sin tamaño"],
        seeds_text="× semilla 42\n= 8 entrenamientos",
        title_a="(a) Partición por vidrio del subconjunto de interés (10 clases, sección 3.1.4)",
        extra_test_note=" (uno por clase)"),
    "agregada": lambda: fig_agregada(
        RES / "binary_aggregated/analysis/figures/esquema_binaria_agregada.png"),
    "onevsrest": lambda: fig_one_vs_rest(
        RES / "binary_one_vs_rest/analysis/figures/esquema_one_vs_rest.png"),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", default=",".join(FIGURES))
    args = ap.parse_args()
    for name in args.only.split(","):
        FIGURES[name.strip()]()


if __name__ == "__main__":
    main()
