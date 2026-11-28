"""Funciones comunes a los análisis.

Lectura de los CSV de predicciones que escribe core/train.py
(test_predictions.csv y val_predictions.csv), paso de especie a familia y
algunas utilidades. No usa torch, así los análisis corren sin GPU y sin las
imágenes.
"""

import glob
import json
import os

import numpy as np
import pandas as pd


REQUIRED_PRED_COLS = ["glass_id", "true_idx", "pred_idx", "true_label", "pred_label"]


def load_predictions(csv_path):
    """Lee un CSV de predicciones escrito por train.save_predictions_csv.

    Falla si faltan las columnas obligatorias.
    """
    df = pd.read_csv(csv_path)
    missing = [c for c in REQUIRED_PRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"A {csv_path} le faltan las columnas {missing}")
    df["glass_id"] = df["glass_id"].astype(str)
    return df


def prob_matrix(df, class_names):
    """Matriz (N, C) de probabilidades a partir de las columnas prob_<clase>.

    Devuelve None si el CSV no tiene esas columnas; pred_prob (la probabilidad
    máxima) está siempre.
    """
    cols = [f"prob_{c}" for c in class_names]
    if all(c in df.columns for c in cols):
        return df[cols].to_numpy(dtype=np.float64)
    return None


def load_class_names(run_dir):
    """Lee class_names.json de la carpeta de una corrida."""
    path = os.path.join(run_dir, "class_names.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Correcciones taxonómicas hechas en los diccionarios después de entrenar. Los
# class_names.json de las corridas tienen el nombre con que se entrenó; los
# análisis lo cambian por el correcto al leerlo.
CLASS_NAME_FIXES = {
    "Lamiaceae_Dicliptera squarrosa": "Acanthaceae_Dicliptera squarrosa",
}


def fix_class_name(class_name):
    """Nombre corregido de la clase (el mismo si no hay corrección)."""
    return CLASS_NAME_FIXES.get(class_name, class_name)


def family_of(class_name):
    """Familia: lo que está antes del primer guion bajo.

    "Fabaceae_Trifolium pratense" -> "Fabaceae". Una clase sin guion bajo ya es
    una familia y se devuelve igual.
    """
    return str(class_name).split("_", 1)[0]


def find_run_dirs(root, pattern="*"):
    """Carpetas de corridas dentro de `root` que coinciden con el patrón, ordenadas."""
    hits = sorted(
        d for d in glob.glob(os.path.join(root, pattern))
        if os.path.isdir(d) and os.path.isfile(os.path.join(d, "test_predictions.csv"))
    )
    return hits


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)
    return path
