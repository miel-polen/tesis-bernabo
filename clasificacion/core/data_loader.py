import os
import re
import torch
import pandas as pd
from sklearn.model_selection import train_test_split
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader, random_split, Subset
from PIL import Image
from clasificacion.config import Config


def _build_size_lookup(csv_path):
    """Arma el proveedor del metadato de tamaño a partir del CSV de metadatos.

    Devuelve un SizeFeatureProvider; ``.get(archivo)`` da un vector float32 de
    largo ``.dim``. El modo (área escalar o vector calibrado en µm), la
    calibración, el logaritmo y el tratamiento de faltantes salen de Config
    (ver size_features.py).
    """
    from clasificacion.core.size_features import build_size_provider

    provider = build_size_provider(
        csv_path,
        mode=getattr(Config, "SIZE_FEATURE_MODE", "scalar"),
        um_per_px=getattr(Config, "SIZE_UM_PER_PX", Config.PIXELS_TO_UM),
        log_transform=getattr(Config, "SIZE_LOG_TRANSFORM", True),
        missing=getattr(Config, "SIZE_MISSING", "median"),
    )
    print(f"[Size] {provider}")
    return provider


def _folder_to_canonical_class(folder_name: str, merge_suffix: bool) -> str:
    """Nombre de la clase a partir del nombre de la carpeta (d338_002 -> d338)."""
    if not merge_suffix:
        return folder_name
    return re.sub(r"_\d+$", "", folder_name)


class CustomPollenDataset(Dataset):
    def __init__(self, root_dir, split_type='train', transform=None, size_lookup=None):
        """
        split_type: 'train', 'val' o 'test'; se leen las carpetas que terminan
        en _{split_type}.
        size_lookup: nombre de archivo -> tamaño del grano (del CSV de metadatos).
        """
        self.root_dir = root_dir
        self.transform = transform
        self.size_lookup = size_lookup
        self.samples = []
        self.classes = []
        self.class_to_idx = {}

        all_folders = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir, d))]
        stats_classes = set()

        suffix = f"_{split_type}"
        relevant_folders = []

        for folder in all_folders:
            if folder.endswith(suffix):
                species_name = folder[:-len(suffix)]
                stats_classes.add(species_name)
                relevant_folders.append((species_name, os.path.join(root_dir, folder)))

        self.classes = sorted(list(stats_classes))
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        for species_name, folder_path in relevant_folders:
            class_idx = self.class_to_idx[species_name]
            glass_id = os.path.basename(folder_path)
            for fname in os.listdir(folder_path):
                if fname.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif')):
                    self.samples.append((os.path.join(folder_path, fname), class_idx, glass_id))

        print(f"[{split_type.upper()}] {len(self.samples)} imágenes en {len(self.classes)} clases.")

    def __len__(self):
        return len(self.samples)

    def get_image_path(self, idx):
        return self.samples[idx][0]

    def get_glass_id(self, idx):
        return self.samples[idx][2]

    def __getitem__(self, idx):
        path, target, _glass_id = self.samples[idx]
        image = Image.open(path).convert('RGB')

        if self.size_lookup is not None:
            fname = os.path.basename(path)
            size_val = self.size_lookup.get(fname)
        else:
            from clasificacion.core.utils import calculate_pollen_size
            size_val = calculate_pollen_size(path, Config.PIXELS_TO_UM)

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(size_val, dtype=torch.float32), target


class FlatClassFolderDataset(Dataset):
    """Una subcarpeta por clase, con las imágenes directamente adentro.

    Con Config.FLAT_MERGE_NUMERIC_SUFFIX, d338 y d338_002 son la misma clase d338.
    """

    def __init__(self, root_dir, transform=None, size_lookup=None, merge_suffix=None):
        self.root_dir = root_dir
        self.transform = transform
        self.size_lookup = size_lookup
        self.samples = []
        self.classes = []
        self.class_to_idx = {}

        if merge_suffix is None:
            merge_suffix = getattr(Config, "FLAT_MERGE_NUMERIC_SUFFIX", True)
        self.merge_suffix = merge_suffix

        all_folders = sorted(
            d
            for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d)) and not d.startswith(".")
        )
        canonical_set = {
            _folder_to_canonical_class(f, merge_suffix) for f in all_folders
        }
        self.classes = sorted(canonical_set)
        self.class_to_idx = {cls_name: i for i, cls_name in enumerate(self.classes)}

        for folder_name in all_folders:
            canonical = _folder_to_canonical_class(folder_name, merge_suffix)
            class_idx = self.class_to_idx[canonical]
            folder_path = os.path.join(root_dir, folder_name)
            for fname in os.listdir(folder_path):
                if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif")):
                    self.samples.append((os.path.join(folder_path, fname), class_idx, folder_name))

        print(
            f"[FLAT] {len(self.samples)} imágenes en {len(self.classes)} clases "
            f"en {root_dir} (merge_suffix={merge_suffix})."
        )

    def __len__(self):
        return len(self.samples)

    def get_image_path(self, idx):
        return self.samples[idx][0]

    def get_glass_id(self, idx):
        return self.samples[idx][2]

    def __getitem__(self, idx):
        path, target, _glass_id = self.samples[idx]
        image = Image.open(path).convert("RGB")

        if self.size_lookup is not None:
            fname = os.path.basename(path)
            size_val = self.size_lookup.get(fname)
        else:
            from clasificacion.core.utils import calculate_pollen_size

            size_val = calculate_pollen_size(path, Config.PIXELS_TO_UM)

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(size_val, dtype=torch.float32), target


def _parse_dictionary_csv(csv_path):
    """Lee el diccionario de vidrios y devuelve (df, class_names, class_to_idx).

    Descarta las filas con usage='ignore'. La clase es "{familia}_{especie}".
    class_names se arma con entrenamiento y test juntos, así los índices son
    los mismos en todos los conjuntos.
    """
    df = pd.read_csv(csv_path)
    df = df[df["usage"].str.strip().str.lower() != "ignore"].copy()
    # "species": familia_especie; "family": todas las especies de una familia
    # en una sola clase
    label_level = getattr(Config, "LABEL_LEVEL", "species")
    if label_level == "family":
        df["real_class"] = df["family"].str.strip()
    else:
        df["real_class"] = df["family"].str.strip() + "_" + df["species"].str.strip()
    df["glass"] = df["glass"].astype(str).str.strip()
    df["usage"] = df["usage"].str.strip().str.lower()
    class_names = sorted(df["real_class"].unique())
    class_to_idx = {c: i for i, c in enumerate(class_names)}
    return df, class_names, class_to_idx


class DictionaryDataset(Dataset):
    """Conjunto armado a partir del diccionario de vidrios.

    Cada fila asigna a un vidrio una clase (familia + especie) y un uso (train
    o test). Se toman todas las carpetas del vidrio (vidrio, vidrio_002,
    vidrio_003, ...).
    """

    def __init__(
        self, root_dir, csv_path, usage, class_names, class_to_idx,
        transform=None, size_lookup=None,
    ):
        self.root_dir = root_dir
        self.transform = transform
        self.size_lookup = size_lookup
        self.samples = []
        self.classes = class_names
        self.class_to_idx = class_to_idx

        df, _, _ = _parse_dictionary_csv(csv_path)
        df_usage = df[df["usage"] == usage]

        all_folders = sorted(
            d
            for d in os.listdir(root_dir)
            if os.path.isdir(os.path.join(root_dir, d)) and not d.startswith(".")
        )
        canonical_to_folders = {}
        for folder in all_folders:
            canon = _folder_to_canonical_class(folder, merge_suffix=True)
            canonical_to_folders.setdefault(canon, []).append(folder)

        for _, row in df_usage.iterrows():
            glass = row["glass"]
            real_class = row["real_class"]
            class_idx = class_to_idx[real_class]
            matching = canonical_to_folders.get(glass, [])
            if not matching and glass.isdigit():
                matching = canonical_to_folders.get(glass.zfill(3), [])
            if not matching:
                print(f"[Aviso] El vidrio '{glass}' ({usage}) no tiene carpetas en disco; se omite.")
                continue
            for folder_name in matching:
                folder_path = os.path.join(root_dir, folder_name)
                for fname in os.listdir(folder_path):
                    if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".gif")):
                        self.samples.append((os.path.join(folder_path, fname), class_idx, glass))

        print(
            f"[DICT-{usage.upper()}] {len(self.samples)} imágenes "
            f"en {len(set(s[1] for s in self.samples))} clases "
            f"(de {len(class_names)} en total)."
        )

    def __len__(self):
        return len(self.samples)

    def get_image_path(self, idx):
        return self.samples[idx][0]

    def get_glass_id(self, idx):
        return self.samples[idx][2]

    def __getitem__(self, idx):
        path, target, _glass_id = self.samples[idx]
        image = Image.open(path).convert("RGB")

        if self.size_lookup is not None:
            fname = os.path.basename(path)
            size_val = self.size_lookup.get(fname)
        else:
            from clasificacion.core.utils import calculate_pollen_size
            size_val = calculate_pollen_size(path, Config.PIXELS_TO_UM)

        if self.transform:
            image = self.transform(image)

        return image, torch.tensor(size_val, dtype=torch.float32), target


def _stratified_indices(labels, split_mode):
    """Devuelve (train_idx, val_idx) o (train_idx, val_idx, test_idx)."""
    n = len(labels)
    indices = list(range(n))
    stratify = labels if len(set(labels)) > 1 else None
    try:
        if split_mode == "train_val":
            train_idx, val_idx = train_test_split(
                indices,
                test_size=Config.TEST_SPLIT_RATIO,
                random_state=Config.SEED,
                shuffle=True,
                stratify=stratify,
            )
            return train_idx, val_idx
        # train_test_val: 60 % entrenamiento, 20 % validación, 20 % test
        tv_idx, test_idx = train_test_split(
            indices,
            test_size=Config.TEST_SPLIT_RATIO,
            random_state=Config.SEED,
            shuffle=True,
            stratify=stratify,
        )
        stratify_tv = [labels[i] for i in tv_idx]
        st2 = stratify_tv if len(set(stratify_tv)) > 1 else None
        train_idx, val_idx = train_test_split(
            tv_idx,
            test_size=0.25,
            random_state=Config.SEED,
            shuffle=True,
            stratify=st2,
        )
        return train_idx, val_idx, test_idx
    except ValueError:
        print(
            "[Aviso] No se pudo estratificar (pocas imágenes en alguna clase); "
            "se divide al azar."
        )
        if split_mode == "train_val":
            return train_test_split(
                indices,
                test_size=Config.TEST_SPLIT_RATIO,
                random_state=Config.SEED,
                shuffle=True,
            )
        tv_idx, test_idx = train_test_split(
            indices,
            test_size=Config.TEST_SPLIT_RATIO,
            random_state=Config.SEED,
            shuffle=True,
        )
        train_idx, val_idx = train_test_split(
            tv_idx,
            test_size=0.25,
            random_state=Config.SEED,
            shuffle=True,
        )
        return train_idx, val_idx, test_idx


def compute_train_size_stats(train_loader):
    """Media y desvío del metadato de tamaño sobre el conjunto de entrenamiento.

    Inicializan la capa FixedStandardize1d (META_NORM="fixed"). Los tamaños se
    leen de size_lookup sin abrir las imágenes; si no hay CSV, se calculan.
    """
    import numpy as _np

    ds = train_loader.dataset
    if isinstance(ds, Subset):
        base = ds.dataset
        indices = list(ds.indices)
    else:
        base = ds
        indices = list(range(len(ds)))

    sizes = []
    lookup = getattr(base, "size_lookup", None)
    for i in indices:
        path = base.samples[i][0]
        fname = os.path.basename(path)
        if lookup is not None:
            sizes.append(_np.asarray(lookup.get(fname), dtype=_np.float64).reshape(-1))
        else:
            from clasificacion.core.utils import calculate_pollen_size
            sizes.append(_np.asarray([calculate_pollen_size(path, Config.PIXELS_TO_UM)],
                                     dtype=_np.float64))
    if not sizes:
        return _np.zeros(1), _np.ones(1)
    arr = _np.vstack(sizes)                    # (N, dim)
    mean = arr.mean(axis=0)
    std = arr.std(axis=0)
    std[std < 1e-8] = 1.0
    return mean, std                            # un valor por dimensión


def _subsample_train_indices(train_idx, samples, frac, seed):
    """Se queda con una fracción `frac` del entrenamiento, estratificada por clase.

    El muestreo depende sólo de `seed`. La validación no se toca.
    """
    if frac >= 1.0:
        return train_idx
    from collections import defaultdict
    import random as _random

    by_class = defaultdict(list)
    for i in train_idx:
        by_class[samples[i][1]].append(i)
    rng = _random.Random(seed)
    kept = []
    for label in sorted(by_class):
        idxs = sorted(by_class[label])
        n_keep = max(1, int(round(len(idxs) * frac)))
        kept.extend(rng.sample(idxs, min(n_keep, len(idxs))))
    kept.sort()
    return kept


def _class_safe_grouped_split(samples, val_frac, seed):
    """Separa vidrios completos para validación sin dejar clases sin entrenamiento.

    GroupShuffleSplit no estratifica por clase y, con tan pocos vidrios por
    clase (mediana 2, varias con uno solo), a menudo manda todos los vidrios de
    una clase a validación. Por eso se reserva un vidrio de cada clase para
    entrenamiento y los de validación se eligen entre los demás.

    Devuelve (train_idx, val_idx), índices sobre `samples`.
    """
    import random
    from collections import defaultdict

    glass_to_class = {}
    glass_to_indices = defaultdict(list)
    for i, (_path, label, glass) in enumerate(samples):
        glass_to_indices[glass].append(i)
        glass_to_class[glass] = label

    by_class = defaultdict(list)
    for glass, label in glass_to_class.items():
        by_class[label].append(glass)

    rng = random.Random(seed)
    candidates = []
    for label in sorted(by_class):
        glasses = sorted(by_class[label])
        rng.shuffle(glasses)
        # glasses[0] queda en entrenamiento; el resto puede ir a validación
        candidates.extend(glasses[1:])
    rng.shuffle(candidates)

    n_target = int(round(val_frac * len(glass_to_class)))
    val_glasses = set(candidates[:n_target])
    if n_target > len(candidates):
        print(f"[DICT][aviso] Sólo se pueden separar {len(candidates)} vidrios sin "
              f"dejar una clase vacía (se buscaban {n_target}).")

    train_idx, val_idx = [], []
    for glass, indices in glass_to_indices.items():
        (val_idx if glass in val_glasses else train_idx).extend(indices)
    train_idx.sort()
    val_idx.sort()

    n_classes_in_train = len({glass_to_class[g] for g in glass_to_indices
                              if g not in val_glasses})
    print(
        f"[DICT] Validación por vidrios: {len(train_idx)} imágenes de entrenamiento y "
        f"{len(val_idx)} de validación; {len(val_glasses)} de {len(glass_to_class)} vidrios "
        f"en validación; {n_classes_in_train}/{len(by_class)} clases en entrenamiento."
    )
    return train_idx, val_idx


def _dictionary_train_val_indices(samples, group_aware, subsample_frac, seed):
    """Divide los vidrios de entrenamiento en entrenamiento y validación.

    Con group_aware=True la validación son vidrios completos, así el early
    stopping se mide sobre ejemplares que el modelo no vio. Si no, se divide
    por imagen, estratificando por clase.
    """
    pool_indices = list(range(len(samples)))
    labels = [s[1] for s in samples]
    groups = [s[2] for s in samples]

    if group_aware:
        train_idx, val_idx = _class_safe_grouped_split(
            samples, Config.TEST_SPLIT_RATIO, seed
        )
    else:
        stratify = labels if len(set(labels)) > 1 else None
        try:
            train_idx, val_idx = train_test_split(
                pool_indices, test_size=Config.TEST_SPLIT_RATIO,
                random_state=seed, shuffle=True, stratify=stratify,
            )
        except ValueError:
            train_idx, val_idx = train_test_split(
                pool_indices, test_size=Config.TEST_SPLIT_RATIO,
                random_state=seed, shuffle=True,
            )
        print(
            f"[DICT] Validación por imagen: {len(train_idx)} de entrenamiento y "
            f"{len(val_idx)} de validación (proporción {Config.TEST_SPLIT_RATIO})"
        )

    train_idx = _subsample_train_indices(train_idx, samples, subsample_frac, seed)
    if subsample_frac < 1.0:
        print(f"[DICT] Entrenamiento submuestreado a {subsample_frac}: {len(train_idx)} imágenes.")
    return train_idx, val_idx


def get_transforms(is_grayscale, is_train=True, color_norm=None):
    transform_list = []

    # Normalización de color opcional, antes de todo lo demás. En gris no se
    # aplica porque el color se descarta igual.
    if color_norm is None:
        color_norm = getattr(Config, "COLOR_NORM", "none")
    if not is_grayscale:
        from clasificacion.core.color_norm import get_color_norm_transform
        cn = get_color_norm_transform(color_norm)
        if cn is not None:
            transform_list.append(cn)

    if is_grayscale:
        transform_list.append(transforms.Grayscale(num_output_channels=3))
    
    if is_train:
        # "default" es el aumento de datos de la tesis. "conservative" reescala y
        # recorta poco, para no sacar del cuadro un grano que ya viene recortado.
        augmentation = getattr(Config, "AUGMENTATION", "default")
        # volteo vertical opcional (los granos no tienen una orientación propia)
        vflip = getattr(Config, "VERTICAL_FLIP", False)
        if augmentation == "conservative":
            transform_list.extend([
                transforms.Resize(256),
                transforms.RandomCrop(224),
                transforms.RandomHorizontalFlip(),
            ])
            if vflip:
                transform_list.append(transforms.RandomVerticalFlip())
            transform_list.append(transforms.RandomRotation(15))
        else:
            rrc_scale = tuple(getattr(Config, "RRC_SCALE", (0.08, 1.0)))
            transform_list.append(transforms.RandomResizedCrop(224, scale=rrc_scale))
            transform_list.append(transforms.RandomHorizontalFlip())
            if vflip:
                transform_list.append(transforms.RandomVerticalFlip())
            transform_list.extend([
                transforms.RandomRotation(15),
                transforms.ColorJitter(brightness=0.2, contrast=0.2)
            ])
    else:
        transform_list.extend([
            transforms.Resize(256),
            transforms.CenterCrop(224)
        ])
        
    transform_list.append(transforms.ToTensor())
    transform_list.append(transforms.Normalize([0.485, 0.456, 0.406], 
                                               [0.229, 0.224, 0.225]))
    
    return transforms.Compose(transform_list)

def get_dataloaders(grayscale=False, split_mode=None):
    if split_mode is None:
        split_mode = Config.SPLIT_MODE

    size_lookup = None
    if Config.METADATA_CSV and os.path.isfile(Config.METADATA_CSV):
        print(f"[Info] Tamaños de los granos desde {Config.METADATA_CSV}")
        size_lookup = _build_size_lookup(Config.METADATA_CSV)
        print(f"[Info] Metadato de tamaño: {size_lookup.n_known} granos, dim={size_lookup.dim} "
              f"({size_lookup.feature_names})")
        Config.SIZE_FEATURE_DIM = size_lookup.dim
    else:
        # Sin CSV el tamaño se mide sobre el recorte y es un solo valor
        Config.SIZE_FEATURE_DIM = 1

    train_transform = get_transforms(grayscale, is_train=True)
    eval_transform = get_transforms(grayscale, is_train=False)

    layout = getattr(Config, "DATASET_LAYOUT", "suffix_splits")

    if layout == "dictionary":
        csv_path = getattr(Config, "DICTIONARY_CSV", None)
        if not csv_path or not os.path.isfile(csv_path):
            raise FileNotFoundError(
                f"DICTIONARY_CSV no está definido o no existe: {csv_path}"
            )
        _, class_names, class_to_idx = _parse_dictionary_csv(csv_path)

        train_pool_ds = DictionaryDataset(
            Config.DATASET_PATH, csv_path, "train", class_names, class_to_idx,
            transform=train_transform, size_lookup=size_lookup,
        )
        train_pool_eval_ds = DictionaryDataset(
            Config.DATASET_PATH, csv_path, "train", class_names, class_to_idx,
            transform=eval_transform, size_lookup=size_lookup,
        )

        jaiio_balance = getattr(Config, "JAIIO_BALANCE", False)
        if jaiio_balance:
            from clasificacion.core.jaiio_balance import balance_per_class, write_balance_log

            csv_stem = os.path.splitext(os.path.basename(csv_path))[0]
            log_dir = os.path.join(getattr(Config, "OUTPUT_DIR", "results"),
                                   "balance_logs")

            sel, comp = balance_per_class(train_pool_ds.samples, Config.SEED)
            # La misma selección en los dos conjuntos, para que los índices de
            # entrenamiento y validación sigan apuntando a las mismas imágenes
            train_pool_ds.samples = [train_pool_ds.samples[i] for i in sel]
            train_pool_eval_ds.samples = [train_pool_eval_ds.samples[i] for i in sel]
            write_balance_log(
                log_dir, csv_stem, "train", train_pool_ds.samples,
                list(range(len(train_pool_ds.samples))), comp, class_names,
            )
            print(
                f"[DICT-BALANCE] Entrenamiento balanceado: {len(sel)} imágenes "
                f"en {len(comp)} clases."
            )

        group_aware = getattr(Config, "GROUP_AWARE_VAL", False)
        subsample_frac = getattr(Config, "TRAIN_SUBSAMPLE_FRAC", 1.0)
        train_idx, val_idx = _dictionary_train_val_indices(
            train_pool_ds.samples, group_aware, subsample_frac, Config.SEED
        )

        test_ds = DictionaryDataset(
            Config.DATASET_PATH, csv_path, "test", class_names, class_to_idx,
            transform=eval_transform, size_lookup=size_lookup,
        )

        if jaiio_balance:
            # El test se balancea aparte, con otra semilla (igual que en build_binary_dataset)
            test_sel, test_comp = balance_per_class(
                test_ds.samples, Config.SEED + 1_000_003
            )
            test_ds.samples = [test_ds.samples[i] for i in test_sel]
            write_balance_log(
                log_dir, csv_stem, "test", test_ds.samples,
                list(range(len(test_ds.samples))), test_comp, class_names,
            )
            print(
                f"[DICT-BALANCE] Test balanceado: {len(test_sel)} imágenes "
                f"en {len(test_comp)} clases."
            )

        train_loader = DataLoader(
            Subset(train_pool_ds, train_idx),
            batch_size=Config.BATCH_SIZE,
            shuffle=True,
            num_workers=Config.NUM_WORKERS,
            drop_last=True,
        )
        val_loader = DataLoader(
            Subset(train_pool_eval_ds, val_idx),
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
        return train_loader, val_loader, test_loader, class_names

    if layout == "class_folders":
        train_ds = FlatClassFolderDataset(
            Config.DATASET_PATH, transform=train_transform, size_lookup=size_lookup
        )
        labels = [s[1] for s in train_ds.samples]
        class_names = train_ds.classes

        if split_mode == "train_val":
            train_idx, val_idx = _stratified_indices(labels, "train_val")
            val_ds = FlatClassFolderDataset(
                Config.DATASET_PATH, transform=eval_transform, size_lookup=size_lookup
            )
            train_loader = DataLoader(
                Subset(train_ds, train_idx),
                batch_size=Config.BATCH_SIZE,
                shuffle=True,
                num_workers=Config.NUM_WORKERS,
                drop_last=True,
            )
            val_loader = DataLoader(
                Subset(val_ds, val_idx),
                batch_size=Config.BATCH_SIZE,
                shuffle=False,
                num_workers=Config.NUM_WORKERS,
            )
            return train_loader, val_loader, None, class_names

        train_idx, val_idx, test_idx = _stratified_indices(labels, "train_test_val")
        val_ds = FlatClassFolderDataset(
            Config.DATASET_PATH, transform=eval_transform, size_lookup=size_lookup
        )
        test_ds = FlatClassFolderDataset(
            Config.DATASET_PATH, transform=eval_transform, size_lookup=size_lookup
        )
        train_loader = DataLoader(
            Subset(train_ds, train_idx),
            batch_size=Config.BATCH_SIZE,
            shuffle=True,
            num_workers=Config.NUM_WORKERS,
            drop_last=True,
        )
        val_loader = DataLoader(
            Subset(val_ds, val_idx),
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
        )
        test_loader = DataLoader(
            Subset(test_ds, test_idx),
            batch_size=Config.BATCH_SIZE,
            shuffle=False,
            num_workers=Config.NUM_WORKERS,
        )
        return train_loader, val_loader, test_loader, class_names

    train_dataset_full = CustomPollenDataset(
        Config.DATASET_PATH, split_type='train', transform=train_transform, size_lookup=size_lookup)
    class_names = train_dataset_full.classes
    test_loader = None

    if split_mode == 'train_test_val':
        dataset_size = len(train_dataset_full)
        val_size = int(Config.TEST_SPLIT_RATIO * dataset_size)
        train_size = dataset_size - val_size

        generator = torch.Generator().manual_seed(Config.SEED)
        train_subset, val_subset = random_split(train_dataset_full, [train_size, val_size], generator=generator)

        train_dataset_eval = CustomPollenDataset(
            Config.DATASET_PATH, split_type='train', transform=eval_transform, size_lookup=size_lookup)
        val_indices = val_subset.indices
        final_val_dataset = Subset(train_dataset_eval, val_indices)
        train_dataset = train_subset

        val_loader = DataLoader(final_val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

        test_dataset = CustomPollenDataset(
            Config.DATASET_PATH, split_type='test', transform=eval_transform, size_lookup=size_lookup)
        test_loader = DataLoader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

    else:
        train_dataset = train_dataset_full
        val_dataset = CustomPollenDataset(
            Config.DATASET_PATH, split_type='val', transform=eval_transform, size_lookup=size_lookup)
        val_loader = DataLoader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False, num_workers=Config.NUM_WORKERS)

    train_loader = DataLoader(train_dataset, batch_size=Config.BATCH_SIZE, shuffle=True, num_workers=Config.NUM_WORKERS, drop_last=True)

    return train_loader, val_loader, test_loader, class_names
