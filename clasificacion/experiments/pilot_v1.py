"""Experimento piloto de la tesis (sección 4.1), con división por imagen.

Se juntan todos los vidrios (de entrenamiento y de test) y se dividen por
imagen, no por vidrio, de modo que imágenes de un mismo preparado quedan en
entrenamiento y en test. Esa filtración infla la exactitud de test; el piloto
sirve sólo como contraste con la división por vidrio y no es comparable con
los demás experimentos.

4 arquitecturas, en gris, sin tamaño, una semilla.

Uso:
    python -m clasificacion.experiments.pilot_v1 --dataset-path RUTA/full_data
"""

import argparse
import copy
import os
from datetime import datetime

import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

import os as _os, sys as _sys
_p = _os.path.abspath(__file__)
while _os.path.basename(_p) != "clasificacion" and _p != _os.path.dirname(_p):
    _p = _os.path.dirname(_p)
_repo = _os.path.dirname(_p)  # carpeta que contiene el paquete
if _repo and _repo not in _sys.path:
    _sys.path.insert(0, _repo)

from clasificacion.config import Config
from clasificacion.core.data_loader import DictionaryDataset, _parse_dictionary_csv, get_transforms
from clasificacion.core.experiment_runner import resolve_data
from clasificacion.core.models import get_model
from clasificacion.core.train import evaluate, train_one_epoch
from clasificacion.core.utils import set_seed


def _combined_samples(root, csv_path, class_names, class_to_idx):
    """Todas las imágenes (ruta, clase, vidrio), de entrenamiento y de test juntas."""
    samples = []
    for usage in ("train", "test"):
        ds = DictionaryDataset(root, csv_path, usage, class_names, class_to_idx)
        samples.extend(ds.samples)
    return samples


def main():
    ap = argparse.ArgumentParser(description="Piloto (sección 4.1), división por imagen.")
    ap.add_argument("--dataset-path", default=Config.DATASET_PATH)
    ap.add_argument("-d", "--dictionary", default="muestras_diccionario.csv")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--models", default="mobilenet_v3_large,densenet121,efficientnet_b0,resnet50")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=Config.NUM_EPOCHS)
    ap.add_argument("--patience", type=int, default=Config.PATIENCE)
    args = ap.parse_args()

    csv_path = resolve_data(args.dictionary)
    Config.DATASET_PATH = args.dataset_path
    set_seed(args.seed)

    df, class_names, class_to_idx = _parse_dictionary_csv(csv_path)
    samples = _combined_samples(args.dataset_path, csv_path, class_names, class_to_idx)
    labels = [s[1] for s in samples]

    # 64/16/20 por imagen; los vidrios se reparten entre los tres conjuntos
    idx = list(range(len(samples)))
    tv_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=args.seed,
                                        stratify=labels)
    tv_labels = [labels[i] for i in tv_idx]
    train_idx, val_idx = train_test_split(tv_idx, test_size=0.2, random_state=args.seed,
                                          stratify=tv_labels)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.output_dir or os.path.join(Config.OUTPUT_DIR, f"pilot_v1_{ts}")
    os.makedirs(out_dir, exist_ok=True)
    device = Config.DEVICE
    rows = []

    for model_name in [m.strip() for m in args.models.split(",") if m.strip()]:
        print(f"\n=== piloto {model_name} (gris, división por imagen) ===")
        train_tf = get_transforms(is_grayscale=True, is_train=True)
        eval_tf = get_transforms(is_grayscale=True, is_train=False)
        ds_train = DictionaryDataset(args.dataset_path, csv_path, "train",
                                     class_names, class_to_idx, transform=train_tf)
        ds_eval = DictionaryDataset(args.dataset_path, csv_path, "train",
                                    class_names, class_to_idx, transform=eval_tf)
        ds_train.samples = samples
        ds_eval.samples = samples

        train_loader = DataLoader(Subset(ds_train, train_idx), batch_size=Config.BATCH_SIZE,
                                  shuffle=True, num_workers=Config.NUM_WORKERS, drop_last=True)
        val_loader = DataLoader(Subset(ds_eval, val_idx), batch_size=Config.BATCH_SIZE,
                                shuffle=False, num_workers=Config.NUM_WORKERS)
        test_loader = DataLoader(Subset(ds_eval, test_idx), batch_size=Config.BATCH_SIZE,
                                 shuffle=False, num_workers=Config.NUM_WORKERS)

        model = get_model(model_name, num_classes=len(class_names), use_metadata=False).to(device)
        criterion = nn.CrossEntropyLoss(label_smoothing=Config.LABEL_SMOOTHING)
        optimizer = optim.Adam(model.parameters(), lr=Config.LEARNING_RATE,
                               weight_decay=Config.WEIGHT_DECAY)

        best_val, best_state, bad = float("inf"), None, 0
        for epoch in range(args.epochs):
            train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)[:2]
            print(f"  época {epoch}: val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            if val_loss < best_val:
                best_val, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
            else:
                bad += 1
                if bad >= args.patience:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        _, test_acc = evaluate(model, test_loader, criterion, device)[:2]
        _, v_acc = evaluate(model, val_loader, criterion, device)[:2]
        print(f"  -> val_acc={v_acc:.4f}  test_acc={test_acc:.4f}")
        rows.append({"model": model_name, "grayscale": True, "split": "leaky_image_level",
                     "val_acc": v_acc, "test_acc": test_acc})
        pd.DataFrame(rows).to_csv(os.path.join(out_dir, "pilot_results.csv"), index=False)

    print(f"\nPiloto terminado -> {out_dir}/pilot_results.csv "
          f"(valores optimistas por la división por imagen; ver sección 4.1)")


if __name__ == "__main__":
    main()
