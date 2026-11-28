import json
import os
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import Subset
from tqdm import tqdm
from clasificacion.config import Config
from clasificacion.core.utils import set_seed, EarlyStopping, save_plots, plot_confusion_matrix
from clasificacion.core.data_loader import get_dataloaders
from clasificacion.core.losses import build_criterion
from clasificacion.core.models import get_model


def classification_metrics(labels, preds, pos_label=None):
    """Métricas de clasificación.

    F1, precisión y recall macro, exactitud balanceada, F1 ponderado y
    exactitud. Si se da pos_label (problemas binarios), también precisión,
    recall y F1 de la clase positiva.
    """
    keys = [
        "macro_f1", "balanced_accuracy", "weighted_f1", "accuracy",
        "macro_precision", "macro_recall",
        "precision", "recall", "f1",
    ]
    if not labels:
        return {k: float("nan") for k in keys}

    metrics = {
        "macro_f1": float(f1_score(labels, preds, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, preds)),
        "weighted_f1": float(f1_score(labels, preds, average="weighted", zero_division=0)),
        "accuracy": float(accuracy_score(labels, preds)),
        "macro_precision": float(
            precision_score(labels, preds, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(labels, preds, average="macro", zero_division=0)
        ),
    }
    if pos_label is not None:
        metrics["precision"] = float(
            precision_score(labels, preds, pos_label=pos_label,
                            average="binary", zero_division=0)
        )
        metrics["recall"] = float(
            recall_score(labels, preds, pos_label=pos_label,
                         average="binary", zero_division=0)
        )
        metrics["f1"] = float(
            f1_score(labels, preds, pos_label=pos_label,
                     average="binary", zero_division=0)
        )
    else:
        metrics["precision"] = metrics["macro_precision"]
        metrics["recall"] = metrics["macro_recall"]
        metrics["f1"] = metrics["macro_f1"]
    return metrics

def train_one_epoch(model, loader, criterion, optimizer, device,
                    use_mixup=False, mixup_alpha=0.0, mixup_mode="mixup"):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    mix_rng = np.random.default_rng() if use_mixup else None

    for images, sizes, labels in tqdm(loader, desc="Entrenamiento", leave=False):
        images = images.to(device)
        sizes = sizes.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if use_mixup and mixup_alpha > 0:
            from clasificacion.core.training_recipe import mixup_batch, mixup_loss
            images, sizes, y_a, y_b, lam = mixup_batch(
                images, sizes, labels, mixup_alpha, mode=mixup_mode, rng=mix_rng
            )
            outputs = model(images, sizes)
            loss = mixup_loss(criterion, outputs, y_a, y_b, lam)
        else:
            outputs = model(images, sizes)
            loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    return running_loss / total, correct / total

def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, sizes, labels in tqdm(loader, desc="Evaluación", leave=False):
            images = images.to(device)
            sizes = sizes.to(device)
            labels = labels.to(device)
            
            outputs = model(images, sizes)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    return running_loss / total, correct / total, all_labels, all_preds


def predict_loader(model, loader, device):
    """Predice sobre un loader sin mezclar y junta las salidas de cada imagen.

    Devuelve (labels, preds, probs) en el orden del loader; probs es un array
    (N, num_classes) con las probabilidades softmax.
    """
    model.eval()
    all_probs = []
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for images, sizes, labels in tqdm(loader, desc="Predicción", leave=False):
            images = images.to(device)
            sizes = sizes.to(device)

            outputs = model(images, sizes)
            probs = torch.softmax(outputs, dim=1)
            _, predicted = torch.max(outputs, 1)

            all_probs.append(probs.cpu())
            all_preds.extend(predicted.cpu().numpy().tolist())
            all_labels.extend(labels.numpy().tolist())

    probs_arr = torch.cat(all_probs).numpy() if all_probs else None
    return all_labels, all_preds, probs_arr


def _loader_sample_metadata(loader):
    """Devuelve (rutas, vidrios, índices) en el orden del loader.

    Supone que el loader no mezcla (así son los de validación y test).
    """
    ds = loader.dataset
    if isinstance(ds, Subset):
        base = ds.dataset
        indices = list(ds.indices)
    else:
        base = ds
        indices = list(range(len(ds)))
    paths = [base.get_image_path(i) for i in indices]
    glasses = [base.get_glass_id(i) for i in indices]
    return paths, glasses, indices


def save_predictions_csv(loader, model, device, class_names, csv_path):
    """Guarda las predicciones de cada imagen en un CSV y devuelve la exactitud."""
    labels, preds, probs = predict_loader(model, loader, device)
    paths, glasses, _ = _loader_sample_metadata(loader)

    n = len(labels)
    data = {
        "image_path": paths,
        "glass_id": glasses,
        "true_idx": labels,
        "pred_idx": preds,
        "true_label": [class_names[i] for i in labels],
        "pred_label": [class_names[i] for i in preds],
        "pred_prob": [float(probs[i, preds[i]]) for i in range(n)] if n else [],
        "max_logit_prob": [float(probs[i].max()) for i in range(n)] if n else [],
    }
    df = pd.DataFrame(data)
    if n:
        for ci, cname in enumerate(class_names):
            df[f"prob_{cname}"] = probs[:, ci]
    df.to_csv(csv_path, index=False)

    acc = float((df["true_idx"] == df["pred_idx"]).mean()) if n else float("nan")
    return acc


def run_experiment(model_name, grayscale, use_pollen_size=True,
                   split_mode=None, weight_decay=None, label_smoothing=None):
    """Entrena un modelo, lo evalúa y guarda todo en una carpeta de OUTPUT_DIR."""
    if split_mode is None: split_mode = Config.SPLIT_MODE
    if weight_decay is None: weight_decay = Config.WEIGHT_DECAY
    if label_smoothing is None: label_smoothing = Config.LABEL_SMOOTHING

    # Nombre de la corrida. Los scripts de análisis buscan las carpetas por el
    # sufijo split_v4, así que no hay que cambiarlo.
    mode_str = "gray" if grayscale else "rgb"
    size_str = "size" if use_pollen_size else "nosize"

    if split_mode == "train_val":
        exp_suffix = "no_split_v4"
    else:
        exp_suffix = "split_v4"

    # weight decay y label smoothing van en el nombre sólo si no son los de Config
    wd_str = f"_wd{weight_decay}" if weight_decay != Config.WEIGHT_DECAY else ""
    ls_str = f"_ls{label_smoothing}" if label_smoothing != Config.LABEL_SMOOTHING else ""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{model_name}_{mode_str}_{size_str}_{exp_suffix}{wd_str}{ls_str}_{timestamp}"

    output_dir = os.path.join(Config.OUTPUT_DIR, exp_name)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n[Run] Corrida: {exp_name}")
    print(f"Carpeta: {output_dir}")
    print(f"Gris={grayscale}, tamaño={use_pollen_size}, WD={weight_decay}, LS={label_smoothing}, división={split_mode}")

    set_seed(Config.SEED)

    train_loader, val_loader, test_loader, class_names = get_dataloaders(grayscale, split_mode=split_mode)
    num_classes = len(class_names)

    # En los binarios agregados la clase positiva es la que no es Agrupae
    pos_label = None
    if num_classes == 2:
        non_agrupae = [
            i for i, c in enumerate(class_names)
            if not str(c).lower().startswith("agrupae")
        ]
        if len(non_agrupae) == 1:
            pos_label = non_agrupae[0]

    model = get_model(model_name, num_classes, use_metadata=use_pollen_size).to(Config.DEVICE)

    # Con META_NORM="fixed" hay que cargar la media y el desvío del
    # entrenamiento; si no, la capa usa 0 y 1
    if use_pollen_size and getattr(Config, "META_NORM", "batchnorm") == "fixed":
        from clasificacion.core.data_loader import compute_train_size_stats
        _mean, _std = compute_train_size_stats(train_loader)
        model.set_meta_stats(_mean, _std)
        _m = np.round(np.asarray(_mean, dtype=float), 4).tolist()
        _s = np.round(np.asarray(_std, dtype=float), 4).tolist()
        print(f"[Tamaño] Normalización fija desde el entrenamiento (dim={model.meta_dim}): "
              f"media={_m} desvío={_s}")

    # La pérdida sale de Config.LOSS_TYPE y Config.CLASS_WEIGHTING
    criterion = build_criterion(
        Config,
        train_dataset=train_loader.dataset,
        num_classes=num_classes,
        device=Config.DEVICE,
        label_smoothing=label_smoothing,
    )

    # Receta de entrenamiento; por defecto Adam con una sola tasa,
    # ReduceLROnPlateau sobre la pérdida de validación, sin congelar y sin mixup
    from clasificacion.core.training_recipe import build_optimizer, build_scheduler, set_backbone_requires_grad
    Config.WEIGHT_DECAY = weight_decay
    freeze_epochs = getattr(Config, "FREEZE_BACKBONE_EPOCHS", 0)
    use_mixup = getattr(Config, "USE_MIXUP", False)
    mixup_alpha = getattr(Config, "MIXUP_ALPHA", 0.0)
    mixup_mode = getattr(Config, "MIXUP_MODE", "mixup")

    if freeze_epochs > 0:
        set_backbone_requires_grad(model, False)
        print(f"[Receta] Extractor congelado las primeras {freeze_epochs} épocas.")
    optimizer = build_optimizer(model, Config)
    scheduler, sched_step_mode = build_scheduler(optimizer, Config, Config.NUM_EPOCHS)
    print(f"[Receta] scheduler={getattr(Config,'SCHEDULER','plateau')} "
          f"augmentation={getattr(Config,'AUGMENTATION','default')} "
          f"mixup={use_mixup} backbone_lr_mult={getattr(Config,'BACKBONE_LR_MULT',1.0)}")
    early_stopping = EarlyStopping(patience=Config.PATIENCE, path=os.path.join(output_dir, 'best_model.pth'), verbose=True)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    for epoch in range(Config.NUM_EPOCHS):
        print(f"Época {epoch+1}/{Config.NUM_EPOCHS}")

        # se descongela el extractor al terminar las épocas congeladas
        if freeze_epochs > 0 and epoch == freeze_epochs:
            set_backbone_requires_grad(model, True)
            optimizer = build_optimizer(model, Config)
            scheduler, sched_step_mode = build_scheduler(
                optimizer, Config, Config.NUM_EPOCHS - epoch
            )
            print(f"[Receta] Extractor descongelado en la época {epoch+1}; se rearma el optimizador.")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, Config.DEVICE,
            use_mixup=use_mixup, mixup_alpha=mixup_alpha, mixup_mode=mixup_mode,
        )
        val_loss, val_acc, val_labels, val_preds = evaluate(model, val_loader, criterion, Config.DEVICE)

        if sched_step_mode == "val_loss":
            scheduler.step(val_loss)
        else:
            scheduler.step()
        lr = optimizer.param_groups[0]["lr"]

        print(f"Pérdida entr.: {train_loss:.4f} | Exactitud entr.: {train_acc:.4f}")
        print(f"Pérdida val.: {val_loss:.4f} | Exactitud val.: {val_acc:.4f}")

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        metrics_df = pd.DataFrame({
            'epoch': range(1, epoch + 2),
            'train_loss': train_losses,
            'val_loss': val_losses,
            'train_acc': train_accs,
            'val_acc': val_accs
        })
        metrics_df.to_csv(os.path.join(output_dir, 'metrics.csv'), index=False)

        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping.")
            break

    model.load_state_dict(torch.load(os.path.join(output_dir, 'best_model.pth')))

    best_val_loss, best_val_acc, val_labels, val_preds = evaluate(model, val_loader, criterion, Config.DEVICE)
    print(f"Mejor modelo: pérdida val. {best_val_loss:.4f} | exactitud val. {best_val_acc:.4f}")

    save_plots(train_losses, val_losses, train_accs, val_accs, output_dir)
    plot_confusion_matrix(val_labels, val_preds, class_names, os.path.join(output_dir, 'val_confusion_matrix.png'))

    val_metrics = classification_metrics(val_labels, val_preds, pos_label=pos_label)

    results = {
        "model": model_name,
        "grayscale": grayscale,
        "use_pollen_size": use_pollen_size,
        "split_mode": split_mode,
        "weight_decay": weight_decay,
        "label_smoothing": label_smoothing,
        "loss_type": getattr(Config, "LOSS_TYPE", "ce"),
        "class_weighting": getattr(Config, "CLASS_WEIGHTING", False),
        "pos_label": pos_label,
        "pos_class": class_names[pos_label] if pos_label is not None else None,
        "val_acc": best_val_acc,
        "val_loss": best_val_loss,
        "val_macro_f1": val_metrics["macro_f1"],
        "val_balanced_accuracy": val_metrics["balanced_accuracy"],
        "val_weighted_f1": val_metrics["weighted_f1"],
        "val_precision": val_metrics["precision"],
        "val_recall": val_metrics["recall"],
        "val_f1": val_metrics["f1"],
        "val_macro_precision": val_metrics["macro_precision"],
        "val_macro_recall": val_metrics["macro_recall"],
        "test_acc": None,
        "test_loss": None,
        "test_macro_f1": None,
        "test_balanced_accuracy": None,
        "test_weighted_f1": None,
        "test_precision": None,
        "test_recall": None,
        "test_f1": None,
        "test_macro_precision": None,
        "test_macro_recall": None,
    }

    if test_loader:
        print("Evaluación en test...")
        test_loss, test_acc, test_labels, test_preds = evaluate(model, test_loader, criterion, Config.DEVICE)
        print(f"Pérdida test: {test_loss:.4f} | Exactitud test: {test_acc:.4f}")
        plot_confusion_matrix(test_labels, test_preds, class_names, os.path.join(output_dir, 'test_confusion_matrix.png'))

        test_metrics = classification_metrics(test_labels, test_preds, pos_label=pos_label)
        results["test_acc"] = test_acc
        results["test_loss"] = test_loss
        results["test_macro_f1"] = test_metrics["macro_f1"]
        results["test_balanced_accuracy"] = test_metrics["balanced_accuracy"]
        results["test_weighted_f1"] = test_metrics["weighted_f1"]
        results["test_precision"] = test_metrics["precision"]
        results["test_recall"] = test_metrics["recall"]
        results["test_f1"] = test_metrics["f1"]
        results["test_macro_precision"] = test_metrics["macro_precision"]
        results["test_macro_recall"] = test_metrics["macro_recall"]
        print(
            f"F1 macro test: {test_metrics['macro_f1']:.4f} | "
            f"Exactitud balanceada test: {test_metrics['balanced_accuracy']:.4f}"
        )

    # Predicciones por imagen y datos de la división, para los análisis
    # posteriores (matrices de confusión, McNemar, recall por clase) sin tener
    # que volver a cargar los modelos
    with open(os.path.join(output_dir, "class_names.json"), "w", encoding="utf-8") as f:
        json.dump(list(class_names), f, indent=2, ensure_ascii=False)

    val_pred_acc = save_predictions_csv(
        val_loader, model, Config.DEVICE, class_names,
        os.path.join(output_dir, "val_predictions.csv"),
    )
    print(f"val_predictions.csv guardado (exactitud: {val_pred_acc:.4f})")

    if test_loader:
        test_pred_acc = save_predictions_csv(
            test_loader, model, Config.DEVICE, class_names,
            os.path.join(output_dir, "test_predictions.csv"),
        )
        print(f"test_predictions.csv guardado (exactitud: {test_pred_acc:.4f})")

    _, _, train_indices = _loader_sample_metadata(train_loader)
    _, _, val_indices = _loader_sample_metadata(val_loader)
    split_info = {
        "seed": Config.SEED,
        "split_mode": split_mode,
        "dataset_layout": getattr(Config, "DATASET_LAYOUT", "suffix_splits"),
        "num_train": len(train_indices),
        "num_val": len(val_indices),
        "num_test": len(test_loader.dataset) if test_loader else 0,
        "train_indices": train_indices,
        "val_indices": val_indices,
    }
    with open(os.path.join(output_dir, "split_info.json"), "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    return results

if __name__ == "__main__":
    Config.NUM_EPOCHS = 1
    Config.MODELS_TO_RUN = ["resnet50"]
    run_experiment("resnet50", True)
