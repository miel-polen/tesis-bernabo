"""Entrenamiento y test usan las mismas clases con los mismos índices."""

from clasificacion.core.data_loader import DictionaryDataset, _parse_dictionary_csv, get_transforms


def test_dictionary_train_test_classes_consistent(dictionary_csv, dataset_path):
    _, class_names, class_to_idx = _parse_dictionary_csv(dictionary_csv)
    tf = get_transforms(True, is_train=False)

    train_ds = DictionaryDataset(dataset_path, dictionary_csv, "train",
                                 class_names, class_to_idx, transform=tf, size_lookup=None)
    test_ds = DictionaryDataset(dataset_path, dictionary_csv, "test",
                                class_names, class_to_idx, transform=tf, size_lookup=None)

    assert train_ds.classes == test_ds.classes == list(class_names)
    assert len(train_ds) > 0 and len(test_ds) > 0

    assert isinstance(train_ds.get_image_path(0), str)
    assert train_ds.get_glass_id(0) is not None
