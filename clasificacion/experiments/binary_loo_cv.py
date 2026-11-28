#!/usr/bin/env python3
"""Validación cruzada dejando afuera un vidrio positivo, para los binarios uno contra el resto
(sección 4.4.3).

En cada pliegue se reserva para test un vidrio del taxón, se arma REST
balanceado con las imágenes de las demás clases y se valida sobre otro vidrio
positivo del entrenamiento (vidrios completos, nunca granos sueltos).

Uso:
  python -m clasificacion.experiments.binary_loo_cv --dataset-path RUTA/full_data \
      --output-dir results/clasificacion/binary_loo_cv

Prueba rápida (un pliegue, 2 épocas):
  python -m clasificacion.experiments.binary_loo_cv --dataset-path RUTA/full_data \
      --targets Helianthus_annus --fold-limit 1 --epochs 2 \
      --output-dir results/clasificacion/binary_loo_cv/_prueba
"""

import argparse
import collections
import json
import os
import random
import re
import sys
from datetime import datetime

import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from clasificacion.core.build_binary_dataset import (  # noqa: E402
    NEGATIVE_LABEL,
    POSITIVE_LABEL,
    TARGETS,
    build_binary_problem_fold,
    positive_glasses_for_target,
)
from clasificacion.config import Config  # noqa: E402
from clasificacion.experiments.binary_one_vs_rest import (  # noqa: E402
    METRIC_KEYS,
    _pick_best_device,
    _resolve_path,
    _stratified_train_val_split,
    train_and_evaluate_binary,
)
from clasificacion.core.utils import set_seed  # noqa: E402

DEFAULT_BASE_OUTPUT = os.path.join(Config.OUTPUT_DIR, "binary_loo_cv")
DEFAULT_SEED = 42


def _safe_glass_slug(glass_id: str) -> str:
    """Id del vidrio apto para usar en un nombre de carpeta."""
    return re.sub(r"[^\w.-]+", "_", glass_id)


def split_train_val_for_fold(problem, fold_idx: int, seed: int):
    """Separa la validación dentro del pliegue.

    Los positivos de validación salen de un vidrio completo del entrenamiento
    (o de un corte por granos si hay un solo vidrio). Se agrega una cantidad
    parecida de negativos de REST, también por vidrios completos cuando se puede.

    Devuelve (train_idx, val_idx, val_policy).
    """
    train_samples = problem.train_samples
    positive_train_glasses = set(problem.fold_metadata["positive_train_glasses"])

    rest_indices = []
    pos_by_glass = collections.defaultdict(list)
    for i, (_path, label, glass) in enumerate(train_samples):
        if label == NEGATIVE_LABEL:
            rest_indices.append(i)
        elif glass in positive_train_glasses:
            pos_by_glass[glass].append(i)

    pos_glasses = sorted(pos_by_glass.keys())
    n_pos_glasses = len(pos_glasses)

    if n_pos_glasses >= 2:
        val_glass = pos_glasses[fold_idx % n_pos_glasses]
        val_indices = list(pos_by_glass[val_glass])
        train_pos = [
            idx
            for g, idxs in pos_by_glass.items()
            if g != val_glass
            for idx in idxs
        ]
        val_policy = {
            "val_mode": "grouped",
            "val_glass": val_glass,
            "positive_train_glasses": pos_glasses,
        }
    elif n_pos_glasses == 1:
        pos_indices = pos_by_glass[pos_glasses[0]]
        pos_labels = [POSITIVE_LABEL] * len(pos_indices)
        rel_train, rel_val = _stratified_train_val_split(
            pos_labels, seed + fold_idx, Config.TEST_SPLIT_RATIO
        )
        train_pos = [pos_indices[i] for i in rel_train]
        val_indices = [pos_indices[i] for i in rel_val]
        val_policy = {
            "val_mode": "per_image",
            "fallback_reason": "single_positive_train_glass",
            "positive_train_glasses": pos_glasses,
        }
    else:
        raise RuntimeError("El pliegue no tiene positivos para entrenar.")

    # Si la validación tuviera sólo positivos, la pérdida de validación premiaría
    # al modelo que dice "positivo" a todo y el early stopping elegiría por
    # sensibilidad. Por eso se suman negativos de REST en proporción ~1:1,
    # separados por vidrio para que no se mezclen con el entrenamiento.
    rng = random.Random(seed + fold_idx + 7919)
    rest_by_glass = collections.defaultdict(list)
    for i in rest_indices:
        rest_by_glass[train_samples[i][2]].append(i)
    n_val_neg_target = max(1, len(val_indices))
    rest_glasses = sorted(rest_by_glass.keys())
    rng.shuffle(rest_glasses)
    val_rest, train_rest = [], []
    if len(rest_glasses) >= 2:
        for g in rest_glasses:
            if len(val_rest) < n_val_neg_target:
                val_rest.extend(rest_by_glass[g])
            else:
                train_rest.extend(rest_by_glass[g])
        val_neg_mode = "grouped"
    else:
        shuffled = list(rest_indices)
        rng.shuffle(shuffled)
        val_rest = shuffled[:n_val_neg_target]
        train_rest = shuffled[n_val_neg_target:]
        val_neg_mode = "per_image"

    val_indices = list(val_indices) + val_rest
    val_policy["val_negatives"] = len(val_rest)
    val_policy["val_negative_mode"] = val_neg_mode
    train_indices = train_rest + train_pos
    return train_indices, val_indices, val_policy


def run_single_fold(
    target_key,
    fold_idx,
    positive_test_glass,
    csv_path,
    dataset_root,
    base_output_dir,
    seed,
    num_epochs,
    max_pos,
):
    """Arma un pliegue, entrena y evalúa."""
    print(
        f"\n=== Taxón '{target_key}' | pliegue {fold_idx} | "
        f"vidrio de test {positive_test_glass} | semilla {seed} ==="
    )
    set_seed(seed)
    Config.SEED = int(seed)

    problem = build_binary_problem_fold(
        csv_path=csv_path,
        dataset_root=dataset_root,
        target_key=target_key,
        positive_test_glass=positive_test_glass,
        seed=seed,
        fold_idx=fold_idx,
        max_pos_per_split=max_pos,
    )

    print(
        f"  entrenamiento: {problem.stats['n_train_pos']} pos / "
        f"{problem.stats['n_train_neg']} neg | "
        f"test: {problem.stats['n_test_pos']} pos / "
        f"{problem.stats['n_test_neg']} neg"
    )

    # Ningún vidrio positivo puede estar en los dos lados. Los vidrios de REST sí
    # pueden repetirse; así está pensado el diseño.
    train_pos_glasses = {
        g for _, lbl, g in problem.train_samples if lbl == POSITIVE_LABEL
    }
    test_pos_glasses = {
        g for _, lbl, g in problem.test_samples if lbl == POSITIVE_LABEL
    }
    if train_pos_glasses & test_pos_glasses:
        raise RuntimeError(
            f"Vidrio positivo repetido en el pliegue {fold_idx}: "
            f"{sorted(train_pos_glasses & test_pos_glasses)}"
        )

    glass_slug = _safe_glass_slug(positive_test_glass)
    output_dir = os.path.join(
        base_output_dir, target_key, f"fold_{fold_idx:02d}_glass_{glass_slug}"
    )
    os.makedirs(output_dir, exist_ok=True)

    train_idx, val_idx, val_policy = split_train_val_for_fold(problem, fold_idx, seed)
    with open(os.path.join(output_dir, "val_policy.json"), "w", encoding="utf-8") as f:
        json.dump(val_policy, f, indent=2, ensure_ascii=False)

    return train_and_evaluate_binary(
        problem=problem,
        output_dir=output_dir,
        train_idx=train_idx,
        val_idx=val_idx,
        seed=seed,
        num_epochs=num_epochs,
        target_key=target_key,
        extra_result_fields={
            "fold_idx": fold_idx,
            "positive_test_glass": positive_test_glass,
            "cv_mode": "loo_positive_glass",
        },
    )


def _build_summary(results, base_output_dir):
    """Escribe binary_cv_summary.csv: una fila por pliegue y media y desvío por taxón."""
    summary_rows = [dict(r, row_type="fold") for r in results]

    df = pd.DataFrame(results)
    agg_cols = METRIC_KEYS + [
        "n_train_pos",
        "n_train_neg",
        "n_test_pos",
        "n_test_neg",
        "tn",
        "fp",
        "fn",
        "tp",
    ]
    for target in sorted(df["target"].unique()):
        sub = df[df["target"] == target]
        mean_row = {"target": target, "fold_idx": "MEAN", "row_type": "aggregate"}
        std_row = {"target": target, "fold_idx": "STD", "row_type": "aggregate"}
        for col in agg_cols:
            if col in sub.columns:
                mean_row[col] = float(sub[col].mean())
                std_row[col] = float(sub[col].std(ddof=1)) if len(sub) > 1 else 0.0
        mean_row["n_folds"] = len(sub)
        std_row["n_folds"] = len(sub)
        summary_rows.append(mean_row)
        summary_rows.append(std_row)

    summary_df = pd.DataFrame(summary_rows)
    lead = ["row_type", "target", "fold_idx", "positive_test_glass", "seed"]
    cols = lead + [c for c in summary_df.columns if c not in lead]
    summary_df = summary_df[[c for c in cols if c in summary_df.columns]]

    out_path = os.path.join(base_output_dir, "binary_cv_summary.csv")
    summary_df.to_csv(out_path, index=False)
    print(f"\nResumen en {out_path}")

    per_fold_path = os.path.join(base_output_dir, "binary_cv_per_fold.csv")
    df.to_csv(per_fold_path, index=False)
    print(f"Detalle por pliegue en {per_fold_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("-d", "--dictionary-csv", default="muestras_diccionario.csv")
    parser.add_argument(
        "--dataset-path", default=Config.DATASET_PATH
    )
    parser.add_argument("--output-dir", default=DEFAULT_BASE_OUTPUT)
    parser.add_argument(
        "--targets",
        default=",".join(TARGETS.keys()),
        help=f"Taxones separados por comas. Opciones: {','.join(TARGETS.keys())}",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--epochs", type=int, default=Config.NUM_EPOCHS, help="Máximo de épocas por pliegue."
    )
    parser.add_argument(
        "--max-pos",
        type=int,
        default=None,
        help="Tope de positivos por conjunto, para pruebas rápidas; los negativos se igualan.",
    )
    parser.add_argument(
        "--fold-limit",
        type=int,
        default=None,
        help="Corre como mucho esta cantidad de pliegues por taxón (pruebas rápidas).",
    )
    args = parser.parse_args()

    csv_path = _resolve_path(args.dictionary_csv)
    if not os.path.isfile(csv_path):
        print(f"Error: no existe el diccionario {csv_path}", file=sys.stderr)
        sys.exit(1)
    dataset_root = args.dataset_path
    if not os.path.isdir(dataset_root):
        print(f"Error: no existe la carpeta de imágenes {dataset_root}", file=sys.stderr)
        sys.exit(1)

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    for t in targets:
        if t not in TARGETS:
            print(f"Error: taxón desconocido '{t}'. Opciones: {sorted(TARGETS)}", file=sys.stderr)
            sys.exit(1)

    base_output_dir = os.path.normpath(args.output_dir)
    os.makedirs(base_output_dir, exist_ok=True)
    Config.DEVICE = _pick_best_device()

    print(f"Diccionario    : {csv_path}")
    print(f"Imágenes       : {dataset_root}")
    print(f"Taxones        : {targets}")
    print(f"Semilla        : {args.seed}")
    print(f"Épocas máx.    : {args.epochs}")
    if args.max_pos is not None:
        print(f"Tope positivos : {args.max_pos} por conjunto (prueba rápida)")
    if args.fold_limit is not None:
        print(f"Tope pliegues  : {args.fold_limit} por taxón")

    run_info = {
        "run_timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "dataset_path": dataset_root,
        "dictionary_csv": csv_path,
        "targets": targets,
        "seed": args.seed,
        "epochs": args.epochs,
        "max_pos_per_split": args.max_pos,
        "fold_limit": args.fold_limit,
        "cv_mode": "loo_positive_glass",
        "device": str(Config.DEVICE),
    }
    with open(os.path.join(base_output_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)

    results = []
    for target_key in targets:
        pos_glasses = positive_glasses_for_target(csv_path, dataset_root, target_key)
        fold_glasses = pos_glasses
        if args.fold_limit is not None:
            fold_glasses = fold_glasses[: args.fold_limit]

        fold_plan = {
            "target_key": target_key,
            "cv_mode": "loo_positive_glass",
            "positive_glasses": pos_glasses,
            "folds": [
                {"fold_idx": i, "positive_test_glass": g}
                for i, g in enumerate(fold_glasses)
            ],
        }
        plan_path = os.path.join(base_output_dir, target_key, "fold_plan.json")
        os.makedirs(os.path.dirname(plan_path), exist_ok=True)
        with open(plan_path, "w", encoding="utf-8") as f:
            json.dump(fold_plan, f, indent=2, ensure_ascii=False)

        for fold_idx, test_glass in enumerate(fold_glasses):
            try:
                results.append(
                    run_single_fold(
                        target_key=target_key,
                        fold_idx=fold_idx,
                        positive_test_glass=test_glass,
                        csv_path=csv_path,
                        dataset_root=dataset_root,
                        base_output_dir=base_output_dir,
                        seed=args.seed,
                        num_epochs=args.epochs,
                        max_pos=args.max_pos,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                print(f"Error en {target_key}, pliegue {fold_idx}, vidrio {test_glass}: {exc}")
                import traceback

                traceback.print_exc()

    if results:
        _build_summary(results, base_output_dir)
    else:
        print("\nNingún pliegue terminó bien; no se arma el resumen.")


if __name__ == "__main__":
    main()
