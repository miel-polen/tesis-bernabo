"""Validación cruzada de los binarios dejando un vidrio positivo afuera (sin entrenar)."""

import os
import sys

from clasificacion.core.build_binary_dataset import (
    POSITIVE_LABEL,
    TARGETS,
    build_binary_problem_fold,
    positive_glasses_for_target,
)
from clasificacion.experiments.binary_loo_cv import split_train_val_for_fold

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

EXPECTED_FOLD_COUNTS = {
    "Helianthus_annus": 2,
    "Scutia_buxifolia": 3,
    "Lotus": 4,
    "Echium_plantagineum": 5,
    "Trifolium": 10,
}


def test_positive_glass_count_matches_folds(dictionary_csv, dataset_path, target_key, n_folds):
    glasses = positive_glasses_for_target(dictionary_csv, dataset_path, target_key)
    assert len(glasses) == n_folds, f"{target_key}: se esperaban {n_folds}, hay {glasses}"


def test_fold_positives_disjoint_and_balanced(dictionary_csv, dataset_path):
    target = "Lotus"
    glasses = positive_glasses_for_target(dictionary_csv, dataset_path, target)
    test_glass = glasses[0]

    problem = build_binary_problem_fold(
        csv_path=dictionary_csv,
        dataset_root=dataset_path,
        target_key=target,
        positive_test_glass=test_glass,
        seed=42,
        fold_idx=0,
        max_pos_per_split=30,
    )

    train_pos_glasses = {g for _, lbl, g in problem.train_samples if lbl == POSITIVE_LABEL}
    test_pos_glasses = {g for _, lbl, g in problem.test_samples if lbl == POSITIVE_LABEL}

    assert test_glass not in train_pos_glasses
    assert train_pos_glasses & test_pos_glasses == set()
    assert test_pos_glasses == {test_glass}
    assert problem.stats["n_train_pos"] == problem.stats["n_train_neg"]
    assert problem.stats["n_test_pos"] == problem.stats["n_test_neg"]
    assert problem.fold_metadata["cv_mode"] == "loo_positive_glass"


def test_rest_excludes_held_out_positive_glass(dictionary_csv, dataset_path):
    target = "Helianthus_annus"
    glasses = positive_glasses_for_target(dictionary_csv, dataset_path, target)
    test_glass = glasses[1]

    problem = build_binary_problem_fold(
        csv_path=dictionary_csv,
        dataset_root=dataset_path,
        target_key=target,
        positive_test_glass=test_glass,
        seed=42,
        fold_idx=1,
        max_pos_per_split=20,
    )

    for split_samples in (problem.train_samples, problem.test_samples):
        for _path, label, glass in split_samples:
            if label == 0:  # NEGATIVE_LABEL
                assert glass != test_glass


def test_nested_val_glass_disjoint_when_multiple_pos_train(dictionary_csv, dataset_path):
    target = "Trifolium"
    glasses = positive_glasses_for_target(dictionary_csv, dataset_path, target)
    test_glass = glasses[0]
    problem = build_binary_problem_fold(
        csv_path=dictionary_csv,
        dataset_root=dataset_path,
        target_key=target,
        positive_test_glass=test_glass,
        seed=42,
        fold_idx=0,
        max_pos_per_split=40,
    )

    train_pos_glasses = set(problem.fold_metadata["positive_train_glasses"])
    assert len(train_pos_glasses) >= 2

    train_idx, val_idx, policy = split_train_val_for_fold(problem, fold_idx=0, seed=42)
    assert policy["val_mode"] == "grouped"

    val_glasses = {problem.train_samples[i][2] for i in val_idx}
    train_pos_only = {
        problem.train_samples[i][2]
        for i in train_idx
        if problem.train_samples[i][1] == POSITIVE_LABEL
    }
    assert len(val_glasses) == 1
    assert val_glasses <= train_pos_glasses
    assert val_glasses & train_pos_only == set()

    val_has_rest = any(problem.train_samples[i][1] == 0 for i in val_idx)
    assert not val_has_rest


def test_nested_val_per_image_fallback_heli(dictionary_csv, dataset_path):
    target = "Helianthus_annus"
    glasses = positive_glasses_for_target(dictionary_csv, dataset_path, target)
    assert len(glasses) == 2

    problem = build_binary_problem_fold(
        csv_path=dictionary_csv,
        dataset_root=dataset_path,
        target_key=target,
        positive_test_glass=glasses[0],
        seed=42,
        fold_idx=0,
        max_pos_per_split=20,
    )

    train_idx, val_idx, policy = split_train_val_for_fold(problem, fold_idx=0, seed=42)
    assert policy["val_mode"] == "per_image"
    assert len(train_idx) > 0 and len(val_idx) > 0

    val_pos = [i for i in val_idx if problem.train_samples[i][1] == POSITIVE_LABEL]
    assert val_pos, "la validación tiene que tener imágenes positivas"


def test_all_targets_build_at_least_one_fold(dictionary_csv, dataset_path):
    for target_key in TARGETS:
        glasses = positive_glasses_for_target(dictionary_csv, dataset_path, target_key)
        assert glasses, f"{target_key} no tiene vidrios positivos"
        problem = build_binary_problem_fold(
            csv_path=dictionary_csv,
            dataset_root=dataset_path,
            target_key=target_key,
            positive_test_glass=glasses[0],
            seed=42,
            fold_idx=0,
            max_pos_per_split=10,
        )
        assert problem.stats["n_test_pos"] > 0


def _run_all():
    dictionary_csv = os.path.join(REPO_ROOT, "clasificacion", "data", "muestras_diccionario.csv")
    dataset_path = os.environ.get(
        "POLEN_DATASET_PATH", "/data/data3/Polen-4i/guille/full_data"
    )
    if not os.path.isfile(dictionary_csv):
        print(f"SKIP: no está el diccionario: {dictionary_csv}")
        return 0
    if not os.path.isdir(dataset_path):
        print(f"SKIP: no está el conjunto de imágenes: {dataset_path}")
        return 0

    for target_key, n_folds in EXPECTED_FOLD_COUNTS.items():
        test_positive_glass_count_matches_folds(
            dictionary_csv, dataset_path, target_key, n_folds
        )
    test_fold_positives_disjoint_and_balanced(dictionary_csv, dataset_path)
    test_rest_excludes_held_out_positive_glass(dictionary_csv, dataset_path)
    test_nested_val_glass_disjoint_when_multiple_pos_train(dictionary_csv, dataset_path)
    test_nested_val_per_image_fallback_heli(dictionary_csv, dataset_path)
    test_all_targets_build_at_least_one_fold(dictionary_csv, dataset_path)
    print("Todas las pruebas pasaron")
    return 0


if __name__ == "__main__":
    try:
        import pytest  # noqa: F401
    except ImportError:
        sys.exit(_run_all())
    else:
        raise SystemExit(
            pytest.main([__file__, "-q"])  # type: ignore[name-defined]
        )
