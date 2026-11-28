#!/usr/bin/env python3
"""Recall por clase del factorial de 5 semillas, a partir de las predicciones guardadas.

No hace falta volver a cargar los best_model.pth: train.py carga el mejor
checkpoint antes de escribir test_predictions.csv, así que ese archivo ya tiene
las decisiones de ese modelo para cada imagen. Agregarlo da los mismos números
que reevaluar, y se puede correr sin GPU, sin las imágenes y sin torch.

Salidas, en <base-output-dir>/analysis/:
  per_class_recall_by_run.csv     una fila por corrida y clase
  per_class_recall_by_config.csv  por configuración: media, desvío e IC 95 % entre semillas
  worst_classes_summary.csv       clases por debajo de --recall-threshold en la mejor
                                  configuración de ranking_report.csv

Uso:
  python -m clasificacion.analysis.per_class_recall --base-output-dir results/clasificacion/main_factorial
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import classification_report, confusion_matrix

from clasificacion.core.common import fix_class_name

REPO_ROOT = Path(__file__).resolve().parents[2]

EXP_RE = re.compile(
    r"^(resnet50|densenet121|efficientnet_b0|mobilenet_v3_large)_"
    r"(gray|rgb)_(nosize|size)_"
)

CONFIG_COLS = ["model", "grayscale", "use_pollen_size"]

PRED_CSV = "test_predictions.csv"


def parse_experiment_dir(name: str) -> tuple[str, bool, bool]:
    m = EXP_RE.match(name)
    if not m:
        raise ValueError(f"No se entiende el nombre de carpeta: {name}")
    return m.group(1), m.group(2) == "gray", m.group(3) == "size"


def _discover_runs(base_output_dir: Path):
    """Devuelve (semilla, carpeta, modelo, gris, usa_tamaño) por corrida.

    Cuenta toda corrida que tenga test_predictions.csv; no hacen falta los
    checkpoints.
    """
    for seed_name in sorted(os.listdir(base_output_dir)):
        if not seed_name.startswith("seed_"):
            continue
        seed_dir = base_output_dir / seed_name
        if not seed_dir.is_dir():
            continue
        seed_val = int(seed_name.replace("seed_", ""))
        for exp_dir in sorted(seed_dir.iterdir()):
            if not exp_dir.is_dir():
                continue
            if not (exp_dir / PRED_CSV).is_file():
                continue
            try:
                model_name, grayscale, use_pollen_size = parse_experiment_dir(exp_dir.name)
            except ValueError:
                continue
            yield seed_val, exp_dir, model_name, grayscale, use_pollen_size


def _class_names_from_dictionary(dictionary_csv: str) -> list[str]:
    """Lista de clases de respaldo: los Familia_Especie de los vidrios no ignorados, ordenados."""
    df = pd.read_csv(dictionary_csv)
    keep = df[df["usage"].isin(["train", "test"])]
    return sorted({f"{r.family}_{r.species}" for r in keep.itertuples()})


def _class_names_for_run(exp_dir: Path, fallback: list[str]) -> list[str]:
    """Usa el class_names.json de la corrida, que fija el orden de los índices."""
    path = exp_dir / "class_names.json"
    if path.is_file():
        return [fix_class_name(c) for c in json.loads(path.read_text(encoding="utf-8"))]
    return fallback


def _test_loss_lookup(seed_dir: Path) -> dict[tuple[str, bool, bool], float]:
    """configuración -> test_loss, del benchmark_results.csv de la semilla.

    La pérdida de test no sale de las predicciones, así que se toma de las
    métricas que ya escribió el experimento. Si falta el archivo, la columna
    queda en NaN.
    """
    path = seed_dir / "benchmark_results.csv"
    if not path.is_file():
        return {}
    df = pd.read_csv(path)
    if "test_loss" not in df.columns:
        return {}
    out = {}
    for row in df.itertuples():
        key = (str(row.model), bool(row.grayscale), bool(row.use_pollen_size))
        out[key] = float(row.test_loss)
    return out


def _aggregate_by_config(run_df: pd.DataFrame) -> pd.DataFrame:
    records = []
    grouped = run_df.groupby(CONFIG_COLS + ["class_name"], dropna=False)
    for keys, g in grouped:
        model, grayscale, use_pollen_size, class_name = keys
        recalls = g["recall"].to_numpy(dtype=float)
        n = len(recalls)
        mean = float(np.mean(recalls))
        std = float(np.std(recalls, ddof=1)) if n > 1 else 0.0
        # t de Student con n-1 grados de libertad (n = semillas que hay), no 1,96
        ci95 = float(stats.t.ppf(0.975, n - 1) * std / math.sqrt(n)) if n > 1 else 0.0
        records.append(
            {
                "model": model,
                "grayscale": grayscale,
                "use_pollen_size": use_pollen_size,
                "class_name": class_name,
                "recall_mean": mean,
                "recall_std": std,
                "recall_ci95": ci95,
                "precision_mean": float(g["precision"].mean()),
                "f1_mean": float(g["f1"].mean()),
                "support": int(g["support"].iloc[0]),
                "n_seeds": n,
            }
        )
    return pd.DataFrame(records)


def _worst_classes_summary(config_df: pd.DataFrame, ranking_df: pd.DataFrame, threshold: float):
    if ranking_df.empty or config_df.empty:
        return pd.DataFrame()
    top = ranking_df.iloc[0]
    mask = (
        (config_df["model"] == top["model"])
        & (config_df["grayscale"] == top["grayscale"])
        & (config_df["use_pollen_size"] == top["use_pollen_size"])
    )
    best = config_df[mask].copy()
    worst = best[best["recall_mean"] < threshold].sort_values("recall_mean")
    worst["best_config"] = top["config_label"]
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Recall por clase a partir de los test_predictions.csv."
    )
    parser.add_argument(
        "--base-output-dir",
        default=os.path.join("results", "clasificacion", "main_factorial"),
        help="Carpeta con las subcarpetas seed_*/.",
    )
    parser.add_argument(
        "--dictionary-csv",
        default=str(REPO_ROOT / "clasificacion" / "data" / "muestras_diccionario.csv"),
        help="Lista de clases para las corridas que no tengan class_names.json.",
    )
    parser.add_argument(
        "--dataset-path",
        default=None,
        help="Se ignora; este análisis no abre las imágenes.",
    )
    parser.add_argument(
        "--recall-threshold",
        type=float,
        default=0.5,
        help="Umbral para worst_classes_summary.csv.",
    )
    parser.add_argument(
        "--write-confusion-json",
        action="store_true",
        help="Escribe test_confusion_matrix_counts.json en la carpeta de cada corrida.",
    )
    args = parser.parse_args()

    if args.dataset_path:
        print("Aviso: --dataset-path se ignora; el recall sale de las predicciones guardadas.",
              file=sys.stderr)

    base_output_dir = Path(args.base_output_dir).resolve()
    analysis_dir = base_output_dir / "analysis"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    runs = list(_discover_runs(base_output_dir))
    if not runs:
        print(
            f"No hay ningún {PRED_CSV} en {base_output_dir}. Se buscan en "
            f"seed_*/<configuración>/{PRED_CSV}, como los escribe clasificacion/core/train.py.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"{len(runs)} corridas con predicciones guardadas")

    fallback_names = _class_names_from_dictionary(args.dictionary_csv)
    loss_cache: dict[Path, dict] = {}
    rows: list[dict] = []

    for seed_val, exp_dir, model_name, grayscale, use_pollen_size in runs:
        print(
            f"[seed={seed_val}] {exp_dir.name} "
            f"(gray={grayscale}, size={use_pollen_size})",
            flush=True,
        )

        df = pd.read_csv(exp_dir / PRED_CSV, usecols=["true_idx", "pred_idx"])
        y_true = df["true_idx"].to_numpy(dtype=int)
        y_pred = df["pred_idx"].to_numpy(dtype=int)

        class_names = _class_names_for_run(exp_dir, fallback_names)
        num_classes = len(class_names)
        test_acc = float((y_true == y_pred).mean())

        seed_dir = exp_dir.parent
        if seed_dir not in loss_cache:
            loss_cache[seed_dir] = _test_loss_lookup(seed_dir)
        test_loss = loss_cache[seed_dir].get(
            (model_name, grayscale, use_pollen_size), float("nan")
        )

        report = classification_report(
            y_true,
            y_pred,
            labels=list(range(num_classes)),
            target_names=class_names,
            output_dict=True,
            zero_division=0,
        )

        if args.write_confusion_json:
            cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
            (exp_dir / "test_confusion_matrix_counts.json").write_text(
                json.dumps(
                    {"class_names": class_names, "confusion_matrix": cm.tolist()},
                    indent=2,
                ),
                encoding="utf-8",
            )

        for cname in class_names:
            stats = report.get(cname, {})
            rows.append(
                {
                    "seed": seed_val,
                    "experiment_folder": exp_dir.name,
                    "model": model_name,
                    "grayscale": grayscale,
                    "use_pollen_size": use_pollen_size,
                    "class_name": cname,
                    "recall": round(float(stats.get("recall", 0.0)), 6),
                    "precision": round(float(stats.get("precision", 0.0)), 6),
                    "f1": round(float(stats.get("f1-score", 0.0)), 6),
                    "support": int(stats.get("support", 0)),
                    "test_acc": round(test_acc, 8),
                    "test_loss": test_loss,
                }
            )

    run_df = pd.DataFrame(rows)
    by_run_path = analysis_dir / "per_class_recall_by_run.csv"
    run_df.to_csv(by_run_path, index=False)
    print(f"Escrito {by_run_path} ({len(run_df)} filas)")

    config_df = _aggregate_by_config(run_df)
    by_config_path = analysis_dir / "per_class_recall_by_config.csv"
    config_df.to_csv(by_config_path, index=False)
    print(f"Escrito {by_config_path} ({len(config_df)} filas)")

    ranking_path = analysis_dir / "ranking_report.csv"
    ranking_df = pd.read_csv(ranking_path) if ranking_path.is_file() else pd.DataFrame()

    worst_df = _worst_classes_summary(config_df, ranking_df, args.recall_threshold)
    worst_path = analysis_dir / "worst_classes_summary.csv"
    worst_df.to_csv(worst_path, index=False)
    print(f"Escrito {worst_path} ({len(worst_df)} filas)")


if __name__ == "__main__":
    main()
