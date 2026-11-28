#!/usr/bin/env python3
"""Cuánto cambian los resultados del factorial si se sacan algunas clases, sin reentrenar.

train.py guarda en test_predictions.csv la probabilidad de cada clase
(columnas prob_<clase>) para cada imagen. Con eso se puede armar a posteriori
un clasificador de K clases a partir del de 30: se sacan las imágenes cuya clase
real está excluida y se toma el argmax sobre las columnas que quedan (es lo
mismo que poner en -inf los logits de las excluidas).

No equivale a reentrenar con K clases. La red igual reservó capacidad y salidas
para las clases excluidas, y el early stopping y el suavizado de etiquetas
trabajaron con todas. Es un análisis de sensibilidad.

Buena parte de la mejora es aritmética: viene de dejar de evaluar clases que
fallaban, no de clasificar mejor las que quedan. Por eso el informe separa
tres pasos:

  (1) todas las clases y todas las imágenes
  (2) mismas predicciones, sin las imágenes de las clases excluidas
  (3) además, argmax restringido a las clases que quedan

(2)-(1) es la parte aritmética y (3)-(2) lo que se gana al liberar esas clases.

Uso:
  python -m clasificacion.analysis.class_exclusion_sensitivity \
      --base-output-dir results/clasificacion/main_factorial \
      --exclude "Lamiaceae_Mentha pulegium,Anacardiaceae_Schinus longifolia"
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score

EXP_RE = re.compile(
    r"^(resnet50|densenet121|efficientnet_b0|mobilenet_v3_large)_"
    r"(gray|rgb)_(nosize|size)_"
)

PROB_PREFIX = "prob_"


def _score(df: pd.DataFrame, drop: list[str]) -> dict:
    """Métricas sin las clases de drop, volviendo a decidir entre las que quedan."""
    prob_cols = [c for c in df.columns if c.startswith(PROB_PREFIX)]
    classes = [c[len(PROB_PREFIX):] for c in prob_cols]
    keep = [c for c in classes if c not in drop]
    keep_cols = [PROB_PREFIX + c for c in keep]

    sub = df[~df.true_label.isin(drop)]
    if sub.empty:
        return dict(acc=np.nan, macro_f1=np.nan, bal_acc=np.nan, n=0, diverted=np.nan)

    y = sub.true_label.to_numpy()
    pred = np.asarray(keep)[sub[keep_cols].to_numpy().argmax(1)]
    return dict(
        acc=float((pred == y).mean()),
        macro_f1=float(f1_score(y, pred, average="macro", zero_division=0)),
        bal_acc=float(balanced_accuracy_score(y, pred)),
        n=int(len(sub)),
        # fracción de los granos que quedan que el modelo mandaba a una clase excluida
        diverted=float(sub.pred_label.isin(drop).mean()) if drop else 0.0,
        # exactitud sobre las mismas imágenes sin volver a decidir (la parte aritmética)
        acc_images_only=float((sub.pred_label.to_numpy() == y).mean()),
    )


def _discover(base: Path):
    for seed_name in sorted(os.listdir(base)):
        if not seed_name.startswith("seed_"):
            continue
        seed_dir = base / seed_name
        if not seed_dir.is_dir():
            continue
        seed = int(seed_name.replace("seed_", ""))
        for run in sorted(seed_dir.iterdir()):
            m = EXP_RE.match(run.name)
            if not (run.is_dir() and m and (run / "test_predictions.csv").is_file()):
                continue
            yield seed, run, m.group(1), m.group(2) == "gray", m.group(3) == "size"


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Sensibilidad del factorial a la exclusión de clases, sin reentrenar."
    )
    ap.add_argument("--base-output-dir", default=os.path.join("results", "clasificacion", "main_factorial"))
    ap.add_argument(
        "--exclude", required=True,
        help="Clases a excluir, separadas por comas (nombres exactos Familia_Especie).",
    )
    ap.add_argument("--out-dir", default=None, help="Por defecto, <base-output-dir>/analysis")
    args = ap.parse_args()

    drop = [c.strip() for c in args.exclude.split(",") if c.strip()]
    base = Path(args.base_output_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else base / "analysis"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = list(_discover(base))
    if not runs:
        print(f"No hay corridas con test_predictions.csv en {base}", file=sys.stderr)
        sys.exit(1)
    print(f"Recalculando {len(runs)} corridas sin {len(drop)} clase(s): {drop}")

    rows = []
    for i, (seed, run, model, gray, use_size) in enumerate(runs, 1):
        test = pd.read_csv(run / "test_predictions.csv")
        val_path = run / "val_predictions.csv"
        val = pd.read_csv(val_path) if val_path.is_file() else None

        known = {c[len(PROB_PREFIX):] for c in test.columns if c.startswith(PROB_PREFIX)}
        missing = [c for c in drop if c not in known]
        if missing:
            print(f"\nError: {missing} no es una clase de {run.name}", file=sys.stderr)
            sys.exit(1)

        full, cut = _score(test, []), _score(test, drop)
        rec = dict(
            seed=seed, model=model, grayscale=gray, use_pollen_size=use_size,
            n_test_full=full["n"], n_test_kept=cut["n"],
            test_acc_full=full["acc"], test_acc_images_only=cut["acc_images_only"],
            test_acc_kept=cut["acc"],
            test_macro_f1_full=full["macro_f1"], test_macro_f1_kept=cut["macro_f1"],
            test_bal_acc_full=full["bal_acc"], test_bal_acc_kept=cut["bal_acc"],
            diverted_share=cut["diverted"],
        )
        if val is not None:
            rec["val_acc_full"] = _score(val, [])["acc"]
            rec["val_acc_kept"] = _score(val, drop)["acc"]
        rows.append(rec)
        print(f"\r  {i}/{len(runs)}", end="", flush=True)
    print()

    df = pd.DataFrame(rows)
    per_run = out_dir / "class_exclusion_by_run.csv"
    df.to_csv(per_run, index=False)
    print(f"Escrito {per_run} ({len(df)} filas)")

    cfg_cols = ["model", "grayscale", "use_pollen_size"]
    agg = df.groupby(cfg_cols).agg(
        n=("seed", "size"),
        test_acc_full_mean=("test_acc_full", "mean"),
        test_acc_kept_mean=("test_acc_kept", "mean"),
        test_acc_kept_std=("test_acc_kept", "std"),
        test_macro_f1_kept_mean=("test_macro_f1_kept", "mean"),
        test_bal_acc_kept_mean=("test_bal_acc_kept", "mean"),
        val_acc_kept_mean=("val_acc_kept", "mean") if "val_acc_kept" in df else ("test_acc_kept", "mean"),
    ).reset_index()
    agg["delta_pp"] = 100 * (agg.test_acc_kept_mean - agg.test_acc_full_mean)
    agg = agg.sort_values("test_acc_kept_mean", ascending=False).reset_index(drop=True)
    agg.insert(0, "rank", agg.index + 1)
    by_cfg = out_dir / "class_exclusion_by_config.csv"
    agg.to_csv(by_cfg, index=False)
    print(f"Escrito {by_cfg} ({len(agg)} filas)")

    # descomposición en la mejor configuración
    top = agg.iloc[0]
    sel = df[(df.model == top.model) & (df.grayscale == top.grayscale)
             & (df.use_pollen_size == top.use_pollen_size)]
    a = 100 * sel.test_acc_full.mean()
    b = 100 * sel.test_acc_images_only.mean()
    c = 100 * sel.test_acc_kept.mean()

    lines = [
        "# Sensibilidad a la exclusión de clases (sin reentrenar)",
        "",
        f"Clases excluidas ({len(drop)}): " + ", ".join(f"`{c_}`" for c_ in drop),
        f"Imágenes de test: {int(df.n_test_full.iloc[0])} -> {int(df.n_test_kept.iloc[0])} "
        f"(se retiran {int(df.n_test_full.iloc[0] - df.n_test_kept.iloc[0])})",
        "",
        "## Ranking sin las clases excluidas",
        "",
        "| # | Modelo | Entrada | Tamaño | Test acc (todas) | Test acc (restantes) | Delta | DE |",
        "|---|--------|---------|--------|-----------------:|---------------------:|------:|---:|",
    ]
    for _, r in agg.iterrows():
        lines.append(
            f"| {r['rank']} | {r.model} | {'Gris' if r.grayscale else 'RGB'} | "
            f"{'Sí' if r.use_pollen_size else 'No'} | {100*r.test_acc_full_mean:.2f} | "
            f"{100*r.test_acc_kept_mean:.2f} | {r.delta_pp:+.2f} | {100*r.test_acc_kept_std:.2f} |"
        )
    lines += [
        "",
        "## Descomposición de la mejora (mejor configuración)",
        "",
        "| Paso | Test acc |",
        "|------|---------:|",
        f"| (1) conjunto completo de clases | {a:.2f} % |",
        f"| (2) se sacan las imágenes de las clases excluidas | {b:.2f} % ({b-a:+.2f} pp) |",
        f"| (3) + argmax restringido a las clases restantes | {c:.2f} % ({c-b:+.2f} pp) |",
        "",
        f"De los {c-a:+.2f} pp totales, {b-a:.2f} pp son aritméticos (dejar de evaluar clases "
        f"que fallaban) y {c-b:.2f} pp son mejora sobre las clases que quedan. "
        f"En esta configuración, el {100*sel.diverted_share.mean():.2f} % de los granos de las "
        f"clases que quedan se clasificaba como alguna de las excluidas "
        f"({100*df.diverted_share.mean():.2f} % promediando las {len(df)} corridas).",
        "",
        "> No es un experimento reentrenado con menos clases: la red reservó capacidad y "
        "salidas para las clases excluidas, y el early stopping usó la pérdida de "
        "validación con todas las clases. Es un análisis de sensibilidad.",
    ]
    report = out_dir / "class_exclusion_report.md"
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Escrito {report}")
    print(f"\n  (1) {a:.2f} %  ->  (2) {b:.2f} % ({b-a:+.2f})  ->  (3) {c:.2f} % ({c-b:+.2f})")


if __name__ == "__main__":
    main()
