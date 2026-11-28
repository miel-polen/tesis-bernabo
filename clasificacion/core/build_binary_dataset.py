"""Problemas binarios uno contra el resto, balanceados, a partir del diccionario de vidrios.

Para cada taxón objetivo:

  - clase positiva: todas las imágenes del taxón (en Trifolium se juntan
    T. repens y T. pratense en una sola clase);
  - clase negativa ("REST"): una mezcla de todas las demás clases, con más o
    menos la misma cantidad de imágenes de cada una, hasta igualar la cantidad
    de positivos.

Entrenamiento y test se arman por vidrio: los de entrenamiento salen de los
vidrios con usage == train y los de test de los vidrios con usage == test.
Como cada vidrio tiene un solo uso, ninguno aparece en los dos conjuntos.

El resto se muestrea por separado en entrenamiento y en test, según la
semilla. Si a una clase no le alcanzan las imágenes, lo que falta se reparte
entre las demás, y se devuelve cuántas imágenes aportó cada clase (se guarda
en rest_composition.json).

No se usan los diccionarios *_vs_agrupado.csv: su clase agregada está muy
desbalanceada y el de Trifolium no incluye T. repens.
"""

import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset

from clasificacion.core.data_loader import _folder_to_canonical_class, _parse_dictionary_csv

# REST es la clase negativa (0) y el taxón objetivo la positiva (1)
NEGATIVE_LABEL = 0
POSITIVE_LABEL = 1
BINARY_CLASS_NAMES = ["REST", "POSITIVE"]

# Los cinco problemas binarios: cada taxón con los pares (familia, especie)
# que forman su clase positiva
TARGETS: Dict[str, List[Tuple[str, str]]] = {
    "Helianthus_annus": [("Asteraceae", "Helianthus annus")],
    "Scutia_buxifolia": [("Rhamnaceae", "Scutia buxifolia")],
    "Lotus": [("Fabaceae", "Lotus")],
    "Echium_plantagineum": [("Boraginaceae", "Echium plantagineum")],
    "Trifolium": [
        ("Fabaceae", "Trifolium repens"),
        ("Fabaceae", "Trifolium pratense"),
    ],
}

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp", ".gif")


def _real_class(family: str, species: str) -> str:
    """Nombre de clase igual al del diccionario: familia_especie."""
    return f"{family.strip()}_{species.strip()}"


def positive_classes_for_target(target_key: str) -> List[str]:
    if target_key not in TARGETS:
        raise KeyError(
            f"Taxón desconocido: '{target_key}'. Opciones: {sorted(TARGETS)}"
        )
    return [_real_class(fam, sp) for fam, sp in TARGETS[target_key]]


def _canonical_to_folders(dataset_root: str) -> Dict[str, List[str]]:
    """Vidrio -> carpetas en disco.

    Igual que en DictionaryDataset: 004 y 004_002 son el vidrio 004.
    """
    canonical_to_folders: Dict[str, List[str]] = {}
    for folder in sorted(os.listdir(dataset_root)):
        full = os.path.join(dataset_root, folder)
        if not os.path.isdir(full) or folder.startswith("."):
            continue
        canon = _folder_to_canonical_class(folder, merge_suffix=True)
        canonical_to_folders.setdefault(canon, []).append(folder)
    return canonical_to_folders


def _glass_image_paths(
    glass: str, canonical_to_folders: Dict[str, List[str]], dataset_root: str
) -> List[str]:
    """Rutas de las imágenes de un vidrio, ordenadas (prueba también con ceros a la izquierda)."""
    matching = canonical_to_folders.get(glass, [])
    if not matching and glass.isdigit():
        matching = canonical_to_folders.get(glass.zfill(3), [])
    paths: List[str] = []
    for folder_name in matching:
        folder_path = os.path.join(dataset_root, folder_name)
        for fname in sorted(os.listdir(folder_path)):
            if fname.lower().endswith(IMAGE_EXTENSIONS):
                paths.append(os.path.join(folder_path, fname))
    return sorted(paths)


def _balanced_water_fill(
    class_caps: Dict[str, int], target_total: int, rng: random.Random
) -> Dict[str, int]:
    """Reparte target_total elementos entre las clases lo más parejo posible.

    Cada clase aporta como máximo class_caps[c]. Se llena por rondas iguales y,
    cuando una clase se agota, lo que falta se reparte entre las otras.
    """
    classes = sorted(class_caps)
    alloc = {c: 0 for c in classes}
    active = [c for c in classes if class_caps[c] > 0]
    remaining = min(target_total, sum(class_caps.values()))

    while remaining > 0 and active:
        per = max(1, remaining // len(active))
        progressed = False
        for c in list(active):
            if remaining <= 0:
                break
            room = class_caps[c] - alloc[c]
            if room <= 0:
                active.remove(c)
                continue
            take = min(per, room, remaining)
            alloc[c] += take
            remaining -= take
            progressed = True
            if alloc[c] >= class_caps[c]:
                active.remove(c)
        if not progressed:
            break
    return {c: n for c, n in alloc.items() if n > 0}


def _sample_rest(
    class_to_images: Dict[str, List[Tuple[str, str]]],
    target_total: int,
    rng: random.Random,
) -> Tuple[List[Tuple[str, str, str]], Dict[str, int]]:
    """Muestrea la clase REST balanceada.

    class_to_images: clase -> lista de (ruta, vidrio).
    Devuelve (samples, composition): samples es una lista de
    (ruta, clase, vidrio) y composition da la cantidad por clase.
    """
    caps = {c: len(imgs) for c, imgs in class_to_images.items()}
    alloc = _balanced_water_fill(caps, target_total, rng)

    samples: List[Tuple[str, str, str]] = []
    composition: Dict[str, int] = {}
    for cls in sorted(alloc):
        n = alloc[cls]
        pool = sorted(class_to_images[cls])
        chosen = rng.sample(pool, n)
        composition[cls] = n
        for path, glass in chosen:
            samples.append((path, cls, glass))
    return samples, composition


@dataclass
class BinaryProblem:
    """Problema binario de un taxón con una semilla."""

    target_key: str
    positive_classes: List[str]
    seed: int
    # cada muestra es (ruta, etiqueta, vidrio)
    train_samples: List[Tuple[str, int, str]] = field(default_factory=list)
    test_samples: List[Tuple[str, int, str]] = field(default_factory=list)
    rest_composition: Dict[str, dict] = field(default_factory=dict)
    stats: Dict[str, int] = field(default_factory=dict)
    # lo completa build_binary_problem_fold (validación cruzada dejando un vidrio afuera)
    fold_metadata: Dict[str, object] = field(default_factory=dict)

    @property
    def train_glasses(self):
        return {g for _, _, g in self.train_samples}

    @property
    def test_glasses(self):
        return {g for _, _, g in self.test_samples}


def build_binary_problem(
    csv_path: str,
    dataset_root: str,
    target_key: str,
    seed: int,
    max_pos_per_split: Optional[int] = None,
) -> BinaryProblem:
    """Arma el problema uno contra el resto de target_key.

    csv_path: diccionario de vidrios.
    dataset_root: carpeta con las subcarpetas de los vidrios.
    target_key: una de las claves de TARGETS.
    seed: semilla del muestreo de REST.
    max_pos_per_split: tope opcional de positivos por conjunto, para pruebas
        rápidas; los negativos se igualan igual a los positivos.
    """
    positive_classes = positive_classes_for_target(target_key)
    df, _, _ = _parse_dictionary_csv(csv_path)

    canonical_to_folders = _canonical_to_folders(dataset_root)

    def collect(usage: str):
        """Devuelve (positivos, clase -> imágenes negativas) para un uso."""
        sub = df[df["usage"] == usage]
        positives: List[Tuple[str, str]] = []  # (path, glass)
        neg_class_to_images: Dict[str, List[Tuple[str, str]]] = {}
        for _, row in sub.iterrows():
            real_class = row["real_class"]
            glass = row["glass"]
            paths = _glass_image_paths(glass, canonical_to_folders, dataset_root)
            if not paths:
                continue
            if real_class in positive_classes:
                positives.extend((p, glass) for p in paths)
            else:
                neg_class_to_images.setdefault(real_class, []).extend(
                    (p, glass) for p in paths
                )
        return positives, neg_class_to_images

    # generadores separados para entrenamiento y test
    rng_train = random.Random(seed)
    rng_test = random.Random(seed + 1_000_003)

    problem = BinaryProblem(
        target_key=target_key, positive_classes=positive_classes, seed=seed
    )

    for usage, rng in (("train", rng_train), ("test", rng_test)):
        positives, neg_class_to_images = collect(usage)
        positives = sorted(positives)
        if max_pos_per_split is not None and len(positives) > max_pos_per_split:
            positives = rng.sample(positives, max_pos_per_split)
        n_pos = len(positives)

        rest_samples, composition = _sample_rest(neg_class_to_images, n_pos, rng)

        samples: List[Tuple[str, int, str]] = []
        for path, glass in positives:
            samples.append((path, POSITIVE_LABEL, glass))
        for path, _cls, glass in rest_samples:
            samples.append((path, NEGATIVE_LABEL, glass))

        n_neg = len(rest_samples)
        if usage == "train":
            problem.train_samples = samples
        else:
            problem.test_samples = samples

        problem.rest_composition[usage] = {
            "n_positives": n_pos,
            "n_negatives": n_neg,
            "n_other_classes": len(neg_class_to_images),
            "per_class": composition,
        }
        problem.stats[f"n_{usage}_pos"] = n_pos
        problem.stats[f"n_{usage}_neg"] = n_neg

    return problem


def positive_glasses_for_target(
    csv_path: str, dataset_root: str, target_key: str
) -> List[str]:
    """Vidrios de la clase positiva que tienen imágenes en disco, ordenados.

    No mira la columna usage: todos los vidrios positivos pueden ser el que
    queda afuera en la validación cruzada.
    """
    positive_classes = set(positive_classes_for_target(target_key))
    df, _, _ = _parse_dictionary_csv(csv_path)
    canonical_to_folders = _canonical_to_folders(dataset_root)

    glasses: List[str] = []
    for _, row in df.iterrows():
        if row["real_class"] not in positive_classes:
            continue
        glass = row["glass"]
        if _glass_image_paths(glass, canonical_to_folders, dataset_root):
            glasses.append(glass)
    return sorted(set(glasses))


def build_binary_problem_fold(
    csv_path: str,
    dataset_root: str,
    target_key: str,
    positive_test_glass: str,
    seed: int,
    fold_idx: int = 0,
    max_pos_per_split: Optional[int] = None,
) -> BinaryProblem:
    """Problema binario balanceado para un pliegue de la validación cruzada.

    El vidrio positive_test_glass aporta todos los positivos de test y los
    demás vidrios positivos los de entrenamiento. Los negativos salen de
    cualquier vidrio no positivo; se balancean por separado en entrenamiento y
    en test, y un mismo vidrio negativo puede aparecer en los dos.

    No usa la columna usage del diccionario.
    """
    positive_classes = positive_classes_for_target(target_key)
    positive_classes_set = set(positive_classes)
    all_pos_glasses = positive_glasses_for_target(csv_path, dataset_root, target_key)

    if positive_test_glass not in all_pos_glasses:
        raise ValueError(
            f"'{positive_test_glass}' no es un vidrio positivo de '{target_key}'. "
            f"Opciones: {all_pos_glasses}"
        )

    positive_train_glasses = sorted(
        g for g in all_pos_glasses if g != positive_test_glass
    )

    df, _, _ = _parse_dictionary_csv(csv_path)
    canonical_to_folders = _canonical_to_folders(dataset_root)

    def collect_positives(glasses: List[str]) -> List[Tuple[str, str]]:
        out: List[Tuple[str, str]] = []
        for glass in glasses:
            paths = _glass_image_paths(glass, canonical_to_folders, dataset_root)
            out.extend((p, glass) for p in paths)
        return sorted(out)

    def collect_rest_pool() -> Dict[str, List[Tuple[str, str]]]:
        """Imágenes no positivas de todos los vidrios salvo el que queda afuera."""
        neg_class_to_images: Dict[str, List[Tuple[str, str]]] = {}
        for _, row in df.iterrows():
            real_class = row["real_class"]
            glass = row["glass"]
            if real_class in positive_classes_set or glass == positive_test_glass:
                continue
            paths = _glass_image_paths(glass, canonical_to_folders, dataset_root)
            if not paths:
                continue
            neg_class_to_images.setdefault(real_class, []).extend(
                (p, glass) for p in paths
            )
        return neg_class_to_images

    rng_train = random.Random(seed)
    rng_test = random.Random(seed + 1_000_003)
    rest_pool = collect_rest_pool()

    problem = BinaryProblem(
        target_key=target_key,
        positive_classes=positive_classes,
        seed=seed,
        fold_metadata={
            "cv_mode": "loo_positive_glass",
            "fold_idx": fold_idx,
            "positive_test_glass": positive_test_glass,
            "positive_train_glasses": positive_train_glasses,
            "positive_glasses": all_pos_glasses,
        },
    )

    split_specs = (
        ("train", rng_train, collect_positives(positive_train_glasses)),
        ("test", rng_test, collect_positives([positive_test_glass])),
    )

    for split_name, rng, positives in split_specs:
        if max_pos_per_split is not None and len(positives) > max_pos_per_split:
            positives = rng.sample(positives, max_pos_per_split)
        n_pos = len(positives)

        rest_samples, composition = _sample_rest(rest_pool, n_pos, rng)

        samples: List[Tuple[str, int, str]] = []
        for path, glass in positives:
            samples.append((path, POSITIVE_LABEL, glass))
        for path, _cls, glass in rest_samples:
            samples.append((path, NEGATIVE_LABEL, glass))

        n_neg = len(rest_samples)
        if split_name == "train":
            problem.train_samples = samples
        else:
            problem.test_samples = samples

        problem.rest_composition[split_name] = {
            "n_positives": n_pos,
            "n_negatives": n_neg,
            "n_other_classes": len(rest_pool),
            "per_class": composition,
        }
        problem.stats[f"n_{split_name}_pos"] = n_pos
        problem.stats[f"n_{split_name}_neg"] = n_neg

    # ningún vidrio positivo puede estar en entrenamiento y en test
    train_pos_glasses = {g for _, lbl, g in problem.train_samples if lbl == POSITIVE_LABEL}
    test_pos_glasses = {g for _, lbl, g in problem.test_samples if lbl == POSITIVE_LABEL}
    assert positive_test_glass not in train_pos_glasses
    assert train_pos_glasses & test_pos_glasses == set()
    assert test_pos_glasses == {positive_test_glass}
    assert problem.stats["n_train_pos"] == problem.stats["n_train_neg"]
    assert problem.stats["n_test_pos"] == problem.stats["n_test_neg"]

    return problem


class BinaryListDataset(Dataset):
    """Conjunto a partir de una lista de (ruta, etiqueta, vidrio).

    Devuelve (imagen, tamaño, etiqueta) como los demás conjuntos; el tamaño es
    0.0 porque en los binarios no se usa el metadato. Tiene get_image_path y
    get_glass_id para que train.py pueda guardar las predicciones por imagen.
    """

    def __init__(self, samples: List[Tuple[str, int, str]], transform=None):
        self.samples = list(samples)
        self.transform = transform
        self.classes = list(BINARY_CLASS_NAMES)

    def __len__(self):
        return len(self.samples)

    def get_image_path(self, idx):
        return self.samples[idx][0]

    def get_glass_id(self, idx):
        return self.samples[idx][2]

    def __getitem__(self, idx):
        path, target, _glass_id = self.samples[idx]
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(0.0, dtype=torch.float32), target
