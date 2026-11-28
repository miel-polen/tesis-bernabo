"""Balanceo de clases para los experimentos binarios agregados (taxón contra Agrupae).

balance_per_class recorta cada clase a la cantidad de imágenes de la clase más
chica, por separado en entrenamiento y en test. En los diccionarios
*_vs_agrupado.csv eso recorta la clase Agrupae_Clasum hasta igualar al taxón
positivo, que se usa completo.

El recorte se reparte en partes iguales entre los vidrios de cada clase (con
_balanced_water_fill de build_binary_dataset), para que ningún vidrio domine.
La selección depende sólo de la semilla.

write_balance_log deja registradas las imágenes que se usaron de cada vidrio.
"""

import csv
import json
import os
import random
from collections import defaultdict
from typing import Dict, List, Tuple

from clasificacion.core.build_binary_dataset import _balanced_water_fill

Sample = Tuple[str, int, str]


def balance_per_class(
    samples: List[Sample], seed: int
) -> Tuple[List[int], Dict[int, dict]]:
    """Recorta cada clase a la cantidad de imágenes de la clase más chica.

    samples: lista de (ruta, clase, vidrio), como el .samples de un conjunto.
    seed: semilla del muestreo dentro de cada vidrio.

    Devuelve (selected_positions, composition):
      - selected_positions: índices de `samples` que quedan, ordenados.
      - composition: clase -> {vidrio: {"n_available", "n_used"}}.
    """
    by_class_glass: Dict[int, Dict[str, List[int]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for pos, (_path, label, glass) in enumerate(samples):
        by_class_glass[int(label)][glass].append(pos)

    if not by_class_glass:
        return [], {}

    class_totals = {
        label: sum(len(idxs) for idxs in glasses.values())
        for label, glasses in by_class_glass.items()
    }
    target = min(class_totals.values())

    rng = random.Random(seed)
    selected_positions: List[int] = []
    composition: Dict[int, dict] = {}

    for label in sorted(by_class_glass):
        glasses = by_class_glass[label]
        caps = {glass: len(idxs) for glass, idxs in glasses.items()}
        alloc = _balanced_water_fill(caps, target, rng)

        class_comp: Dict[str, dict] = {}
        for glass in sorted(caps):
            n_available = caps[glass]
            n_used = alloc.get(glass, 0)
            if n_used > 0:
                pool = sorted(glasses[glass])
                chosen = rng.sample(pool, n_used)
                selected_positions.extend(chosen)
            class_comp[glass] = {"n_available": n_available, "n_used": n_used}
        composition[label] = class_comp

    selected_positions.sort()
    return selected_positions, composition


def write_balance_log(
    out_dir: str,
    csv_stem: str,
    usage: str,
    samples: List[Sample],
    selected_positions: List[int],
    composition: Dict[int, dict],
    class_names: List[str],
) -> None:
    """Guarda el registro del balanceo de un conjunto (entrenamiento o test).

    Agrega filas a estos archivos, que comparten entrenamiento y test:
      - <csv_stem>_balance_summary.csv: usage, real_class, glass, n_available, n_used
      - <csv_stem>_used_samples.csv: usage, real_class, glass, image_path
      - <csv_stem>_balance_summary.json: los mismos conteos por uso, clase y vidrio
    """
    os.makedirs(out_dir, exist_ok=True)

    def _class_name(label: int) -> str:
        return class_names[label] if 0 <= label < len(class_names) else str(label)

    summary_csv = os.path.join(out_dir, f"{csv_stem}_balance_summary.csv")
    summary_exists = os.path.isfile(summary_csv)
    with open(summary_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not summary_exists:
            writer.writerow(["usage", "real_class", "glass", "n_available", "n_used"])
        for label in sorted(composition):
            for glass in sorted(composition[label]):
                stats = composition[label][glass]
                writer.writerow(
                    [usage, _class_name(label), glass,
                     stats["n_available"], stats["n_used"]]
                )

    used_csv = os.path.join(out_dir, f"{csv_stem}_used_samples.csv")
    used_exists = os.path.isfile(used_csv)
    with open(used_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not used_exists:
            writer.writerow(["usage", "real_class", "glass", "image_path"])
        for pos in selected_positions:
            path, label, glass = samples[pos]
            writer.writerow([usage, _class_name(int(label)), glass, path])

    json_path = os.path.join(out_dir, f"{csv_stem}_balance_summary.json")
    if os.path.isfile(json_path):
        with open(json_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
    else:
        payload = {}
    payload[usage] = {
        _class_name(label): {
            "n_used_total": sum(g["n_used"] for g in composition[label].values()),
            "n_available_total": sum(
                g["n_available"] for g in composition[label].values()
            ),
            "per_glass": composition[label],
        }
        for label in sorted(composition)
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
