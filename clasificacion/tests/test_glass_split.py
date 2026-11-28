"""Ningún vidrio está a la vez en entrenamiento y en test."""

from clasificacion.core.data_loader import _parse_dictionary_csv


def test_train_test_glasses_disjoint(dictionary_csv):
    df, class_names, class_to_idx = _parse_dictionary_csv(dictionary_csv)
    assert "usage" in df.columns and "glass" in df.columns

    train_glasses = set(df[df["usage"] == "train"]["glass"].astype(str))
    test_glasses = set(df[df["usage"] == "test"]["glass"].astype(str))

    overlap = train_glasses & test_glasses
    assert not overlap, f"Vidrios en entrenamiento y en test: {sorted(overlap)}"
    assert train_glasses, "No hay vidrios de entrenamiento."
    assert test_glasses, "No hay vidrios de test."


def test_binary_problem_glasses_disjoint(dictionary_csv, dataset_path):
    """En los binarios tampoco se repiten vidrios entre entrenamiento y test."""
    from clasificacion.core.build_binary_dataset import build_binary_problem

    problem = build_binary_problem(
        csv_path=dictionary_csv, dataset_root=dataset_path,
        target_key="Lotus", seed=42, max_pos_per_split=20,
    )
    overlap = problem.train_glasses & problem.test_glasses
    assert not overlap, f"Vidrios repetidos en el problema binario: {sorted(overlap)}"
