#!/usr/bin/env python3
"""Estabilidad del orden de dificultad de las clases entre las tres mejores configuraciones.

Correlación de Spearman del recall por clase entre cada par de las tres mejores
configuraciones de ranking_report.csv. El valor de cada clase es recall_mean de
per_class_recall_by_config.csv, el recall promedio entre semillas (5 en el
factorial), sobre las 30 clases.

Salida: <base-output-dir>/spearman_top3.csv, una fila por par (rho, p y cantidad
de clases) y dos filas de resumen, min y mean. Además imprime las cinco peores
clases de cada configuración.

Es el respaldo de lo que dice la sección 4.2: el orden de dificultad se mantiene
entre las tres configuraciones (rho medio 0,97, entre 0,96 y 0,98).

Uso:
  python -m clasificacion.analysis.spearman_top3 --base-output-dir results/clasificacion/main_factorial
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

CONFIG_COLS = ["model", "grayscale", "use_pollen_size"]


def _label(model: str, grayscale: bool, use_pollen_size: bool) -> str:
    return f"{model}|{'gray' if grayscale else 'rgb'}|{'size' if use_pollen_size else 'nosize'}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--base-output-dir",
        default=str(Path("results") / "clasificacion" / "main_factorial"),
        help="Carpeta del factorial (con analysis/).",
    )
    parser.add_argument("--top", type=int, default=3, help="Cantidad de configuraciones.")
    parser.add_argument("--worst", type=int, default=5, help="Cantidad de peores clases a mostrar.")
    args = parser.parse_args()

    base_dir = Path(args.base_output_dir)
    analysis_dir = base_dir / "analysis"
    by_config = pd.read_csv(analysis_dir / "per_class_recall_by_config.csv")
    ranking = pd.read_csv(analysis_dir / "ranking_report.csv").head(args.top)

    recalls: dict[str, pd.Series] = {}
    for r in ranking.itertuples():
        mask = (
            (by_config["model"] == r.model)
            & (by_config["grayscale"] == r.grayscale)
            & (by_config["use_pollen_size"] == r.use_pollen_size)
        )
        g = by_config[mask]
        if g.empty:
            raise SystemExit(f"No hay recall por clase de {_label(r.model, r.grayscale, r.use_pollen_size)}")
        label = f"{int(r.rank)}:{_label(r.model, r.grayscale, r.use_pollen_size)}"
        recalls[label] = g.set_index("class_name")["recall_mean"]
        print(f"{label}: {len(g)} clases, n_seeds={sorted(g['n_seeds'].unique().tolist())}")

    df = pd.DataFrame(recalls)
    if df.isna().any().any():
        # si a una configuración le faltara una clase, la muestra se achicaría sin aviso
        raise SystemExit("Las configuraciones no tienen las mismas clases.")

    rows = []
    for a, b in itertools.combinations(df.columns, 2):
        rho, p = spearmanr(df[a], df[b])
        rows.append({"config_a": a, "config_b": b, "spearman_rho": float(rho),
                     "p_value": float(p), "n_classes": len(df)})
    out = pd.DataFrame(rows)
    summary = [
        {"config_a": "min", "config_b": "", "spearman_rho": out["spearman_rho"].min(),
         "p_value": float("nan"), "n_classes": len(df)},
        {"config_a": "mean", "config_b": "", "spearman_rho": out["spearman_rho"].mean(),
         "p_value": float("nan"), "n_classes": len(df)},
    ]
    out = pd.concat([out, pd.DataFrame(summary)], ignore_index=True)

    out_path = base_dir / "spearman_top3.csv"
    out.to_csv(out_path, index=False)
    print(out.to_string(index=False))
    print(f"Escrito {out_path}")

    for col in df.columns:
        worst = (df[col].sort_values().head(args.worst) * 100).round(2)
        print(f"\nPeores {args.worst} clases, {col} (recall_mean, %):")
        print(worst.to_string())


if __name__ == "__main__":
    main()
