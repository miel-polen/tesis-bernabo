"""Metadato de tamaño de cada grano, leído del CSV de la segmentación.

Hay dos modos:

- "scalar": el área del contorno en px² (contour_area_px), una sola dimensión.
  Es el que se usó en la tesis.
- "calibrated": un vector en µm armado con las columnas que tenga el CSV:
    * siempre: d_eq_um = 2*sqrt(área/pi) * um_por_px (diámetro equivalente)
    * con ejes mayor y menor: polar_um, equatorial_um y pe_ratio (P/E)
    * con perímetro: circularity = 4*pi*área / perímetro²
  Las longitudes pueden pasarse a logaritmo; los cocientes quedan como están.

Los granos que no están en el CSV reciben la mediana de cada variable.
get(archivo) devuelve un vector float32 de largo dim.
"""

import os

import numpy as np
import pandas as pd


# Nombres posibles de cada columna (sin distinguir mayúsculas)
_AREA_COLS = ["contour_area_px", "area", "area_px", "mask_area", "region_area", "grain_area"]
_MAJOR_COLS = ["major_axis_length", "major_axis", "axis_major_length", "axis_major",
               "polar_axis", "polar_length", "major_axis_px"]
_MINOR_COLS = ["minor_axis_length", "minor_axis", "axis_minor_length", "axis_minor",
               "equatorial_axis", "equatorial_length", "minor_axis_px"]
_PERIM_COLS = ["perimeter", "perimeter_px", "contour_perimeter", "perimeter_length"]
_EQDIAM_COLS = ["equivalent_diameter", "equivdiameter", "equiv_diameter_px",
                "diameter_px"]  # el de segmentacion: 2*sqrt(A/pi) sobre la foto original


def _find_col(columns, candidates):
    lower = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower:
            return lower[cand.lower()]
    return None


def _grain_filename(original_file, grain_id):
    stem = os.path.splitext(str(original_file))[0]
    return f"{stem}_grain_{int(grain_id):03d}.png"


class SizeFeatureProvider:
    """Nombre de archivo del grano -> vector float32 de largo dim."""

    def __init__(self, table, feature_names, missing_value, source):
        self.table = table
        self.feature_names = list(feature_names)
        self.dim = len(feature_names)
        self._missing = np.asarray(missing_value, dtype=np.float32).reshape(-1)
        self.source = source
        self.n_known = len(table)

    def get(self, filename):
        v = self.table.get(filename)
        if v is None:
            return self._missing
        return v

    def __repr__(self):
        return (f"SizeFeatureProvider(dim={self.dim}, features={self.feature_names}, "
                f"n_known={self.n_known}, source={self.source})")


def build_size_provider(csv_path, mode="calibrated", um_per_px=1.0,
                        log_transform=True, missing="median"):
    """Arma un SizeFeatureProvider a partir del CSV de metadatos.

    csv_path: CSV con original_file, grain_id y una columna de área.
    mode: "calibrated" (vector en µm) o "scalar" (área en px², una dimensión).
    um_per_px: calibración en µm por píxel.
    log_transform: logaritmo de las longitudes (sólo en modo calibrado).
    missing: "median" (mediana de cada variable) o "zero" para los faltantes.
    """
    df = pd.read_csv(csv_path)
    cols = list(df.columns)
    area_col = _find_col(cols, _AREA_COLS)
    if area_col is None:
        raise ValueError(
            f"{csv_path} no tiene columna de área; se buscó {_AREA_COLS}."
        )
    of_col = _find_col(cols, ["original_file", "file", "image", "source_file"])
    gid_col = _find_col(cols, ["grain_id", "grain", "id"])
    if of_col is None or gid_col is None:
        raise ValueError("El CSV tiene que tener las columnas 'original_file' y 'grain_id'.")

    if mode == "scalar":
        # área del contorno sin calibrar, una dimensión
        table = {}
        vals = []
        for _, r in df.iterrows():
            fname = _grain_filename(r[of_col], r[gid_col])
            v = np.asarray([float(r[area_col])], dtype=np.float32)
            table[fname] = v
            vals.append(v[0])
        median = [float(np.median(vals))] if vals else [0.0]
        missing_value = median if missing == "median" else [0.0]
        return SizeFeatureProvider(table, ["contour_area_px"], missing_value,
                                   f"scalar_area:{os.path.basename(csv_path)}")

    # modo calibrado
    major_col = _find_col(cols, _MAJOR_COLS)
    minor_col = _find_col(cols, _MINOR_COLS)
    perim_col = _find_col(cols, _PERIM_COLS)
    eqd_col = _find_col(cols, _EQDIAM_COLS)

    feature_names = ["d_eq_um"]
    is_length = [True]
    if major_col and minor_col:
        feature_names += ["polar_um", "equatorial_um", "pe_ratio"]
        is_length += [True, True, False]
    if perim_col:
        feature_names += ["circularity"]
        is_length += [False]

    table = {}
    matrix = []
    for _, r in df.iterrows():
        area = float(r[area_col])
        area = max(area, 0.0)
        # diámetro equivalente en px; si el CSV lo trae, se usa ese
        if eqd_col is not None and not pd.isna(r[eqd_col]):
            d_eq_px = float(r[eqd_col])
        else:
            d_eq_px = 2.0 * np.sqrt(area / np.pi) if area > 0 else 0.0
        feats = [d_eq_px * um_per_px]

        if major_col and minor_col:
            polar = float(r[major_col]) * um_per_px
            equat = float(r[minor_col]) * um_per_px
            pe = (polar / equat) if equat > 1e-8 else 1.0
            feats += [polar, equat, pe]
        if perim_col:
            perim = float(r[perim_col])
            circ = (4.0 * np.pi * area / (perim ** 2)) if perim > 1e-8 else 0.0
            feats += [circ]

        feats = np.asarray(feats, dtype=np.float64)
        if log_transform:
            for i, lng in enumerate(is_length):
                if lng:
                    feats[i] = np.log(max(feats[i], 1e-6))
        fname = _grain_filename(r[of_col], r[gid_col])
        table[fname] = feats.astype(np.float32)
        matrix.append(feats)

    matrix = np.asarray(matrix) if matrix else np.zeros((0, len(feature_names)))
    if missing == "median" and len(matrix):
        missing_value = np.median(matrix, axis=0).tolist()
    else:
        missing_value = [0.0] * len(feature_names)

    provider = SizeFeatureProvider(
        table, feature_names, missing_value,
        f"calibrated:{os.path.basename(csv_path)}"
        f"[area={area_col},major={major_col},minor={minor_col},perim={perim_col}]",
    )
    return provider
