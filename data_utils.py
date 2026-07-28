"""
data_utils.py
=============

Alles rund um das Laden und Splitten des Oxford-IIIT-Pet-Datasets:

- train_transform / val_test_transform   Transform-Pipelines
- load_full_dataset() / load_raw_dataset()
- get_dataloaders()          70/15/15-Split für die Hyperparameter-Suche
- get_dataloaders_final()    85/15-Split fürs finale Training
- get_val_loader_aug()       Val-Set MIT Augmentation (Robustheits-Check)
- print_class_distribution() Kontrolle der Klassenverteilung

Beispiel:

    from data_utils import get_dataloaders, print_class_distribution

    train_aug_loader, train_noaug_loader, val_loader, test_loader, class_names = get_dataloaders()
    print_class_distribution(val_loader, class_names, title="Val")
"""
from collections import Counter

import torchvision.datasets as datasets
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split
from torch.utils.data import ConcatDataset, DataLoader, Subset

# ---------------------------------------------------------------------------
# 1. Transforms
# ---------------------------------------------------------------------------

# Augmentiert: Flip, Rotation, Farbänderung -> nur fürs Training gedacht
# Wie funktioniert das Transformen, ist da selber ein wechsel drin oder wird immer um 15° gedreht
train_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)

# Bringt nur auf 224x224 und normalisiert, kein Augmentieren
# -> für Val/Test (und für train_noaug zum Vergleich)
val_test_transform = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ]
)


# ---------------------------------------------------------------------------
# 2. Dataset laden
# ---------------------------------------------------------------------------

def load_full_dataset(transform, download=True):
    """
    Lädt 'trainval' UND 'test' von OxfordIIITPet und kombiniert sie zu einem
    Dataset (~7.349 statt nur ~3.680 Bilder).
    """
    trainval = datasets.OxfordIIITPet(root="./data", split="trainval", transform=transform, download=download)
    test = datasets.OxfordIIITPet(root="./data", split="test", transform=transform, download=download)

    combined = ConcatDataset([trainval, test])
    combined.classes = trainval.classes  # ConcatDataset hat das nicht automatisch
    return combined


def load_raw_dataset(download=True):
    """Für EDA: nur Resize + ToTensor, keine Normalisierung."""
    raw_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor()])
    return load_full_dataset(raw_transform, download=download)


# ---------------------------------------------------------------------------
# 3. Split-Logik
# ---------------------------------------------------------------------------

def _make_split(base_dataset, seed=42):
    """Stratifizierter 70/15/15-Split, liefert Index-Listen."""
    indices = list(range(len(base_dataset)))
    labels = [base_dataset[i][1] for i in indices]

    train_idx, temp_idx, _, temp_labels = train_test_split(
        indices, labels, test_size=0.30, stratify=labels, random_state=seed,
    )
    val_idx, test_idx = train_test_split(
        temp_idx, test_size=0.50, stratify=temp_labels, random_state=seed
    )
    return train_idx, val_idx, test_idx


def _make_split_final(base_dataset, seed=42, train_ratio=0.85):
    """Stratifizierter 2-Wege-Split (Train/Val) fürs finale Training."""
    indices = list(range(len(base_dataset)))
    labels = [base_dataset[i][1] for i in indices]

    train_idx, val_idx = train_test_split(
        indices, test_size=1 - train_ratio, stratify=labels, random_state=seed,
    )
    return train_idx, val_idx


# ---------------------------------------------------------------------------
# 4. DataLoader-Aufbau
# ---------------------------------------------------------------------------

def get_dataloaders(batch_size=32, num_workers=4, seed=42):
    """
    Baut alle DataLoader auf einem gemeinsamen, stratifizierten 70/15/15-Split.

    Returns:
        train_aug_loader, train_noaug_loader, val_loader, test_loader, class_names
    """
    base_dataset = load_full_dataset(val_test_transform, download=True)
    class_names = base_dataset.classes

    train_idx, val_idx, test_idx = _make_split(base_dataset, seed=seed)

    train_aug_dataset = load_full_dataset(train_transform, download=False)
    train_noaug_dataset = load_full_dataset(val_test_transform, download=False)

    train_aug_set = Subset(train_aug_dataset, train_idx)
    train_noaug_set = Subset(train_noaug_dataset, train_idx)
    val_set = Subset(base_dataset, val_idx)
    test_set = Subset(base_dataset, test_idx)

    loader_kwargs = dict(num_workers=num_workers, pin_memory=True)
    train_aug_loader = DataLoader(train_aug_set, batch_size=batch_size, shuffle=True, **loader_kwargs)
    train_noaug_loader = DataLoader(train_noaug_set, batch_size=batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, **loader_kwargs)

    print(f"Train : {len(train_aug_set)}")
    print(f"Val   : {len(val_set)}")
    print(f"Test  : {len(test_set)}")

    return train_aug_loader, train_noaug_loader, val_loader, test_loader, class_names


def get_dataloaders_final(batch_size=32, num_workers=0, seed=42, train_ratio=0.85, AUG_FLAG=True):
    """
    85/15-Split fürs finale Training (mehr Trainingsdaten als bei der Suche).
    Liefert nur Train + Val, kein separates Testset.
    """
    base_dataset = load_full_dataset(val_test_transform, download=True)
    class_names = base_dataset.classes

    train_idx, val_idx = _make_split_final(base_dataset, seed=seed, train_ratio=train_ratio)

    train_aug_dataset = load_full_dataset(train_transform if AUG_FLAG else val_test_transform, download=False)

    train_set = Subset(train_aug_dataset, train_idx)
    val_set = Subset(base_dataset, val_idx)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    print(f"[Final Split] Train : {len(train_set)} ({train_ratio*100:.0f}%)")
    print(f"[Final Split] Val   : {len(val_set)} ({(1-train_ratio)*100:.0f}%)")

    return train_loader, val_loader, class_names


def get_val_loader_aug(batch_size=32, num_workers=0, seed=42, train_ratio=0.85):
    """
    Val-Loader MIT Augmentation - gleiche val_idx wie get_dataloaders_final(),
    aber mit train_transform statt val_test_transform. Praktisch, um die
    Robustheit eines Modells gegenüber augmentierten Eingaben zu testen.
    """
    base_dataset = load_full_dataset(val_test_transform, download=True)
    _, val_idx = _make_split_final(base_dataset, seed=seed, train_ratio=train_ratio)

    aug_dataset = load_full_dataset(train_transform, download=False)

    val_set_aug = Subset(aug_dataset, val_idx)
    val_loader_aug = DataLoader(val_set_aug, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)

    print(f"[Val Aug] Val (augmentiert) : {len(val_set_aug)}")
    return val_loader_aug

def get_search_loaders(batch_size=32, num_workers=0, seed=42):
    """
    Loader für die Hyperparameter-Suche: Train (70%, MIT Augmentation)
    und Val (15%). Das Test-Set (15%) wird hier bewusst NICHT zurückgegeben.
    """
    base_dataset = load_full_dataset(val_test_transform, download=True)
    class_names = base_dataset.classes

    train_idx, val_idx, _ = _make_split(base_dataset, seed=seed)

    train_aug_dataset = load_full_dataset(train_transform, download=False)

    train_loader = DataLoader(
        Subset(train_aug_dataset, train_idx), batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True,
    )
    val_loader = DataLoader(
        Subset(base_dataset, val_idx), batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )

    print(f"[Search Split] Train : {len(train_idx)} (70%)")
    print(f"[Search Split] Val   : {len(val_idx)} (15%)")

    return train_loader, val_loader, class_names


def get_final_loaders(batch_size=32, num_workers=0, seed=42, AUG_FLAG=True,
                       monitor_val_ratio=0.1):
    """
    - Train  = ursprüngliches Train(70%) + Val(15%) = 85% Pool
    - Test   = die 15%, die weder Suche noch CV noch Training je gesehen haben

    Early Stopping braucht ein Validierungs-Signal - dafür wird ein kleiner
    Monitor-Split (default 10% des Pools) aus dem 85%-Pool abgezweigt.
    Mit monitor_val_ratio=0: kompletter Pool als Train (dann feste Epochenzahl).
    """
    base_dataset = load_full_dataset(val_test_transform, download=True)
    class_names = base_dataset.classes

    train_idx, val_idx, test_idx = _make_split(base_dataset, seed=seed)
    pool_idx = train_idx + val_idx  # 85% - Test bleibt außen vor

    if monitor_val_ratio and monitor_val_ratio > 0:
        pool_labels = [base_dataset[i][1] for i in pool_idx]
        final_train_idx, monitor_idx = train_test_split(
            pool_idx, test_size=monitor_val_ratio,
            stratify=pool_labels, random_state=seed,
        )
    else:
        final_train_idx, monitor_idx = pool_idx, None

    train_dataset = load_full_dataset(train_transform if AUG_FLAG else val_test_transform, download=False)

    train_loader = DataLoader(
        Subset(train_dataset, final_train_idx), batch_size=batch_size,
        shuffle=True, num_workers=num_workers, pin_memory=True,
    )
    monitor_loader = None
    if monitor_idx is not None:
        monitor_loader = DataLoader(
            Subset(base_dataset, monitor_idx), batch_size=batch_size,
            shuffle=False, num_workers=num_workers, pin_memory=True,
        )
    test_loader = DataLoader(
        Subset(base_dataset, test_idx), batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )

    print(f"[Final Split] Train   : {len(final_train_idx)}")
    if monitor_idx is not None:
        print(f"[Final Split] Monitor : {len(monitor_idx)} (fürs Early Stopping)")
    print(f"[Final Split] Test    : {len(test_idx)} (nie gesehen, nur finale Auswertung)")

    return train_loader, monitor_loader, test_loader, class_names

# loads only the Test Data unaugmented 
def get_test_loader_aug(batch_size=32, num_workers=0, seed=42):
    """Test-Set MIT Augmentation - nur zur Auswertung, kein Leak."""
    base_dataset = load_full_dataset(val_test_transform, download=True)
    _, _, test_idx = _make_split(base_dataset, seed=seed)

    aug_dataset = load_full_dataset(train_transform, download=False)

    test_set_aug = Subset(aug_dataset, test_idx)
    return DataLoader(test_set_aug, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=True)


# ---------------------------------------------------------------------------
# 5. Hilfsfunktionen
# ---------------------------------------------------------------------------

def print_class_distribution(loader, class_names, title="Set"):
    """Kontrolle der Klassenverteilung in einem Loader."""
    labels = [label for _, label in loader.dataset]
    counts = Counter(labels)
    print(f"Label counts in {title}:")
    for label, count in sorted(counts.items()):
        print(f"  {class_names[label]}: {count}")



# ---------------------------------------------------------------------------
# 6. Main
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Debug / Smoke-Test:  python data_utils.py
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import time

    for NW in [0, 2, 4, 8, 10, 12, 14, 16]:
        print(f"\n=== Teste num_workers={NW} ===")
        try:
            train_loader, val_loader, class_names = get_search_loaders(
                batch_size=64, num_workers=NW)

            # Ein paar Batches ziehen und Zeit messen
            t0 = time.time()
            n_batches = 5
            for i, (images, labels) in enumerate(train_loader):
                if i == 0:
                    print(f"  Batch-Shape : {tuple(images.shape)}  Labels: {tuple(labels.shape)}")
                    print(f"  dtype/range : {images.dtype}, min={images.min():.2f}, max={images.max():.2f}")
                if i + 1 >= n_batches:
                    break
            dt = time.time() - t0
            print(f"  {n_batches} Batches in {dt:.2f}s  ->  {n_batches/dt:.1f} Batches/s   [OK]")

        except Exception as e:
            print(f"  [FEHLER] {type(e).__name__}: {e}")
            print(f"  -> num_workers={NW} funktioniert in dieser Umgebung nicht")