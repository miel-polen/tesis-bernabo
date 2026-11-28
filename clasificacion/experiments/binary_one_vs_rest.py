#!/usr/bin/env python3
"""Binarios uno contra el resto balanceados, con 5 semillas (sección 4.4.2).

Para cada uno de los cinco taxones se entrena un clasificador binario taxón
contra REST, donde REST es una mezcla balanceada de todas las demás clases
(ver core/build_binary_dataset.py). Se usa la configuración ganadora del
experimento principal (DenseNet-121 en gris, preentrenada en ImageNet) con las
semillas 42, 123, 2026, 777 y 9999, y se informa media y desvío por taxón.

Taxones:
  - Helianthus_annus      (Asteraceae_Helianthus annus)
  - Scutia_buxifolia      (Rhamnaceae_Scutia buxifolia)
  - Lotus                 (Fabaceae_Lotus)
  - Echium_plantagineum   (Boraginaceae_Echium plantagineum)
  - Trifolium             (Fabaceae_Trifolium repens + Fabaceae_Trifolium pratense)

Salida:
  <base-output-dir>/<taxón>/seed_<semilla>/
      best_model.pth, metrics.json, confusion_matrix.csv,
      test_predictions.csv, rest_composition.json, label_mapping.json
  <base-output-dir>/binary_summary.csv   (cada corrida, más media y desvío por taxón)

Uso:
  python -m clasificacion.experiments.binary_one_vs_rest --dataset-path RUTA/full_data

Prueba rápida (un taxón, 2 épocas, pocos positivos):
  python -m clasificacion.experiments.binary_one_vs_rest --dataset-path RUTA/full_data \
      --targets Lotus --seeds 42 --epochs 2 --max-pos 80

Cada taxón tiene en general un solo vidrio de test, así que la variación entre
semillas refleja sobre todo el muestreo de REST y la optimización, no la
generalización a vidrios nuevos. Para eso está binary_loo_cv.py.
"""

import argparse
import json
import os
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from clasificacion.core.build_binary_dataset import (  # noqa: E402
    BINARY_CLASS_NAMES,
    POSITIVE_LABEL,
    TARGETS,
    BinaryListDataset,
    build_binary_problem,
)
from clasificacion.config import Config  # noqa: E402
from clasificacion.core.data_loader import get_transforms  # noqa: E402
from clasificacion.core.models import get_model  # noqa: E402
from clasificacion.core.train import (  # noqa: E402
    _loader_sample_metadata,
    evaluate,
    predict_loader,
    train_one_epoch,
)
from clasificacion.core.utils import EarlyStopping, set_seed  # noqa: E402

DEFAULT_SEEDS = [42, 123, 2026, 777, 9999]
DEFAULT_BASE_OUTPUT = os.path.join(Config.OUTPUT_DIR, "binary_one_vs_rest")
MODEL_NAME = "densenet121"
GRAYSCALE = True

# métricas que van a binary_summary.csv
METRIC_KEYS = [
    "balanced_accuracy",
    "f1",
    "precision",
    "recall",
    "roc_auc",
    "pr_auc",
]


def _resolve_path(path_arg: str) -> str:
    path_arg = path_arg.strip()
    if os.path.isabs(path_arg):
        return os.path.normpath(path_arg)
    repo_candidate = os.path.normpath(os.path.join(REPO_ROOT, path_arg))
    if os.path.isfile(repo_candidate):
        return repo_candidate
    data_candidate = os.path.join(Config.DATA_DIR, path_arg)
    if os.path.isfile(data_candidate):
        return data_candidate
    return os.path.abspath(path_arg)


def _pick_best_device():
    if torch.cuda.is_available():
        best_gpu, best_free = 0, 0
        for i in range(torch.cuda.device_count()):
            free, _total = torch.cuda.mem_get_info(i)
            if free > best_free:
                best_free, best_gpu = free, i
        device = torch.device(f"cuda:{best_gpu}")
        print(
            f"GPU {best_gpu} ({torch.cuda.get_device_name(best_gpu)}), "
            f"{best_free / 1e9:.1f} GB libres"
        )
        return device
    print("No hay GPU; se usa la CPU")
    return torch.device("cpu")


def _stratified_train_val_split(labels, seed, val_ratio):
    indices = list(range(len(labels)))
    stratify = labels if len(set(labels)) > 1 else None
    try:
        return train_test_split(
            indices,
            test_size=val_ratio,
            random_state=seed,
            shuffle=True,
            stratify=stratify,
        )
    except ValueError:
        return train_test_split(
            indices, test_size=val_ratio, random_state=seed, shuffle=True
        )


def _compute_binary_metrics(y_true, y_pred, y_prob):
    """Métricas binarias, con la clase 1 como positiva."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics = {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)),
        "precision": float(
            precision_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "recall": float(
            recall_score(y_true, y_pred, pos_label=POSITIVE_LABEL, zero_division=0)
        ),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }
    # ROC-AUC y PR-AUC necesitan las dos clases en y_true
    if len(set(y_true.tolist())) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))
        metrics["pr_auc"] = float(average_precision_score(y_true, y_prob))
    else:
        metrics["roc_auc"] = float("nan")
        metrics["pr_auc"] = float("nan")
    return metrics, cm


def train_and_evaluate_binary(
    problem,
    output_dir,
    train_idx,
    val_idx,
    seed,
    num_epochs,
    target_key=None,
    extra_result_fields=None,
):
    """Entrena un clasificador binario y lo evalúa en problem.test_samples.

    train_idx y val_idx son índices de problem.train_samples. Guarda el modelo,
    las métricas, las predicciones y la composición de REST en output_dir, y
    devuelve un diccionario con los resultados.
    """
    target_key = target_key or problem.target_key
    os.makedirs(output_dir, exist_ok=True)

    with open(os.path.join(output_dir, "rest_composition.json"), "w", encoding="utf-8") as f:
        json.dump(problem.rest_composition, f, indent=2, ensure_ascii=False)
    label_payload = {
        "target_key": target_key,
        "positive_classes": problem.positive_classes,
        "class_names": BINARY_CLASS_NAMES,
        "negative_index": 0,
        "positive_index": POSITIVE_LABEL,
    }
    if problem.fold_metadata:
        label_payload["fold_metadata"] = problem.fold_metadata
    with open(os.path.join(output_dir, "label_mapping.json"), "w", encoding="utf-8") as f:
        json.dump(label_payload, f, indent=2, ensure_ascii=False)

    train_tf = get_transforms(GRAYSCALE, is_train=True)
    eval_tf = get_transforms(GRAYSCALE, is_train=False)

    train_pool = BinaryListDataset(problem.train_samples, transform=train_tf)
    val_pool = BinaryListDataset(problem.train_samples, transform=eval_tf)
    test_ds = BinaryListDataset(problem.test_samples, transform=eval_tf)

    train_loader = DataLoader(
        Subset(train_pool, train_idx),
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=Config.NUM_WORKERS,
        drop_last=True,
    )
    val_loader = DataLoader(
        Subset(val_pool, val_idx),
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=Config.NUM_WORKERS,
    )

    model = get_model(MODEL_NAME, num_classes=2, use_metadata=False).to(Config.DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
    optimizer = optim.Adam(
        model.parameters(), lr=Config.LEARNING_RATE, weight_decay=Config.WEIGHT_DECAY
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.1, patience=3
    )
    best_path = os.path.join(output_dir, "best_model.pth")
    early_stopping = EarlyStopping(patience=Config.PATIENCE, path=best_path, verbose=True)

    history = []
    for epoch in range(num_epochs):
        print(f"  Época {epoch + 1}/{num_epochs}")
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, Config.DEVICE
        )
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, Config.DEVICE)
        scheduler.step(val_loss)
        print(
            f"    train_loss={train_loss:.4f} acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} acc={val_acc:.4f}"
        )
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc,
            }
        )
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("  Early stopping.")
            break

    pd.DataFrame(history).to_csv(os.path.join(output_dir, "metrics_history.csv"), index=False)

    model.load_state_dict(torch.load(best_path, map_location=Config.DEVICE))
    y_true, y_pred, probs = predict_loader(model, test_loader, Config.DEVICE)
    y_prob_pos = probs[:, POSITIVE_LABEL].tolist()

    metrics, cm = _compute_binary_metrics(y_true, y_pred, y_prob_pos)

    paths, glasses, _ = _loader_sample_metadata(test_loader)
    pred_df = pd.DataFrame(
        {
            "image_path": paths,
            "glass_id": glasses,
            "y_true": y_true,
            "y_prob": y_prob_pos,
            "y_pred": y_pred,
        }
    )
    pred_df.to_csv(os.path.join(output_dir, "test_predictions.csv"), index=False)

    cm_df = pd.DataFrame(
        cm,
        index=[f"true_{c}" for c in BINARY_CLASS_NAMES],
        columns=[f"pred_{c}" for c in BINARY_CLASS_NAMES],
    )
    cm_df.to_csv(os.path.join(output_dir, "confusion_matrix.csv"))

    result = {
        "target": target_key,
        "seed": seed,
        "n_train_pos": problem.stats["n_train_pos"],
        "n_train_neg": problem.stats["n_train_neg"],
        "n_test_pos": problem.stats["n_test_pos"],
        "n_test_neg": problem.stats["n_test_neg"],
        **metrics,
    }
    if extra_result_fields:
        result.update(extra_result_fields)
    if problem.fold_metadata:
        result["fold_idx"] = problem.fold_metadata.get("fold_idx")
        result["positive_test_glass"] = problem.fold_metadata.get("positive_test_glass")

    with open(os.path.join(output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    print(
        f"  -> bal_acc={metrics['balanced_accuracy']:.4f} f1={metrics['f1']:.4f} "
        f"roc_auc={metrics['roc_auc']:.4f} pr_auc={metrics['pr_auc']:.4f}"
    )
    return result


def run_single_binary(
    target_key, seed, csv_path, dataset_root, base_output_dir, num_epochs, max_pos
):
    """Entrena y evalúa un taxón con una semilla."""
    print(f"\n=== Taxón '{target_key}' | semilla {seed} ===")
    set_seed(seed)
    Config.SEED = int(seed)

    problem = build_binary_problem(
        csv_path=csv_path,
        dataset_root=dataset_root,
        target_key=target_key,
        seed=seed,
        max_pos_per_split=max_pos,
    )

    print(
        f"  train: {problem.stats['n_train_pos']} pos / "
        f"{problem.stats['n_train_neg']} neg | "
        f"test: {problem.stats['n_test_pos']} pos / "
        f"{problem.stats['n_test_neg']} neg"
    )

    overlap = problem.train_glasses & problem.test_glasses
    if overlap:
        raise RuntimeError(
            f"Vidrios repetidos entre entrenamiento y test ({target_key}, semilla {seed}): {sorted(overlap)}"
        )

    output_dir = os.path.join(base_output_dir, target_key, f"seed_{seed}")

    train_labels = [s[1] for s in problem.train_samples]
    train_idx, val_idx = _stratified_train_val_split(
        train_labels, seed, Config.TEST_SPLIT_RATIO
    )

    return train_and_evaluate_binary(
        problem=problem,
        output_dir=output_dir,
        train_idx=train_idx,
        val_idx=val_idx,
        seed=seed,
        num_epochs=num_epochs,
        target_key=target_key,
    )


def _build_summary(results, base_output_dir):
    """Escribe binary_summary.csv: una fila por corrida y media y desvío por taxón."""
    df = pd.DataFrame(results)
    summary_rows = [dict(r, row_type="run") for r in results]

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
        mean_row = {"target": target, "seed": "MEAN", "row_type": "aggregate"}
        std_row = {"target": target, "seed": "STD", "row_type": "aggregate"}
        for col in agg_cols:
            if col in sub:
                mean_row[col] = float(sub[col].mean())
                std_row[col] = float(sub[col].std(ddof=1)) if len(sub) > 1 else 0.0
        summary_rows.append(mean_row)
        summary_rows.append(std_row)

    summary_df = pd.DataFrame(summary_rows)
    lead = ["row_type", "target", "seed"]
    cols = lead + [c for c in summary_df.columns if c not in lead]
    summary_df = summary_df[cols]
    out_path = os.path.join(base_output_dir, "binary_summary.csv")
    summary_df.to_csv(out_path, index=False)
    print(f"\nResumen en {out_path}")
    return out_path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("-d", "--dictionary-csv", default="muestras_diccionario.csv")
    parser.add_argument(
        "--dataset-path", default=Config.DATASET_PATH
    )
    parser.add_argument("--base-output-dir", default=DEFAULT_BASE_OUTPUT)
    parser.add_argument(
        "--targets",
        default=",".join(TARGETS.keys()),
        help=f"Taxones separados por comas. Opciones: {','.join(TARGETS.keys())}",
    )
    parser.add_argument("--seeds", default=",".join(str(x) for x in DEFAULT_SEEDS))
    parser.add_argument(
        "--epochs", type=int, default=Config.NUM_EPOCHS, help="Máximo de épocas por corrida."
    )
    parser.add_argument(
        "--max-pos",
        type=int,
        default=None,
        help="Tope de positivos por conjunto, para pruebas rápidas; los negativos se igualan.",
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
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]

    base_output_dir = os.path.normpath(args.base_output_dir)
    os.makedirs(base_output_dir, exist_ok=True)
    Config.DEVICE = _pick_best_device()

    print(f"Diccionario    : {csv_path}")
    print(f"Imágenes       : {dataset_root}")
    print(f"Taxones        : {targets}")
    print(f"Semillas       : {seeds}")
    print(f"Épocas máx.    : {args.epochs}")
    if args.max_pos is not None:
        print(f"Tope positivos : {args.max_pos} por conjunto (prueba rápida)")

    run_info = {
        "run_timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
        "dataset_path": dataset_root,
        "dictionary_csv": csv_path,
        "model": MODEL_NAME,
        "grayscale": GRAYSCALE,
        "targets": targets,
        "seeds": seeds,
        "epochs": args.epochs,
        "max_pos_per_split": args.max_pos,
        "device": str(Config.DEVICE),
    }
    with open(os.path.join(base_output_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(run_info, f, indent=2)

    results = []
    for target_key in targets:
        for seed in seeds:
            try:
                results.append(
                    run_single_binary(
                        target_key=target_key,
                        seed=seed,
                        csv_path=csv_path,
                        dataset_root=dataset_root,
                        base_output_dir=base_output_dir,
                        num_epochs=args.epochs,
                        max_pos=args.max_pos,
                    )
                )
            except Exception as exc:  # noqa: BLE001
                print(f"Error en {target_key}, semilla {seed}: {exc}")
                import traceback

                traceback.print_exc()

    if results:
        _build_summary(results, base_output_dir)
    else:
        print("\nNinguna corrida terminó bien; no se arma el resumen.")


if __name__ == "__main__":
    main()
