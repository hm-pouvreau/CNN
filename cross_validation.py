"""
cross_validation.py
====================

Zusatzschritt NACH der Optuna-Suche: bestätigt die Top-Kandidaten
(z.B. die 2-3 besten Trials je Modelltyp) per k-fold CV, damit man sieht,
ob der Sieger wirklich besser ist oder nur Glück mit einem Val-Split hatte.

WICHTIG: Das ersetzt NICHT die Optuna-Suche. Alle Trials laufen weiterhin
mit einem einzelnen 70/15-Split + Pruning (billig). Nur die 2-3
Gewinner-Kandidaten am Ende bekommen den ~5x teureren CV-Check.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader, Subset

from config import DEVICE, NUM_CLASSES
from models import PetCNN_Tunable, PetInvertedBottleneckCNN, PetResNet_Tunable
from train_utils import evaluate, init_weights, new_scaler, train_one_epoch


def cross_validate_candidate(base_dataset, train_pool_idx, build_model_fn, hparams,
                              k=5, epochs=30, patience=15, seed=42):
    """
    Führt k-fold CV für EINE Hyperparameter-Konfiguration durch.

    base_dataset   : Dataset, aus dem die Folds gebildet werden
    train_pool_idx : Indizes, die für CV zur Verfügung stehen
                      (= train_idx + val_idx aus dem 70/15/15-Split,
                       OHNE test_idx!)
    build_model_fn : Funktion ohne Argumente, die ein frisches Modell liefert
    hparams        : dict mit lr, batch_size etc. (aus trial.params)
    k              : Anzahl Folds

    Returns:
        mean_val_acc, std_val_acc, fold_accs
    """
    labels = [base_dataset[i][1] for i in train_pool_idx]
    train_pool_idx = np.array(train_pool_idx)

    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    positions = np.arange(len(train_pool_idx))

    fold_accs = []

    for fold_num, (train_pos, val_pos) in enumerate(skf.split(positions, labels)):
        print(f"\n--- Fold {fold_num + 1}/{k} ---")

        fold_train_idx = train_pool_idx[train_pos].tolist()
        fold_val_idx = train_pool_idx[val_pos].tolist()

        train_set = Subset(base_dataset, fold_train_idx)
        val_set = Subset(base_dataset, fold_val_idx)

        train_loader = DataLoader(train_set, batch_size=hparams["batch_size"], shuffle=True,
                                   num_workers=0, pin_memory=True)
        val_loader = DataLoader(val_set, batch_size=hparams["batch_size"], shuffle=False,
                                 num_workers=0, pin_memory=True)

        model = build_model_fn()
        model.apply(init_weights)

        optimizer = torch.optim.Adam(model.parameters(), lr=hparams["lr"])
        criterion = nn.CrossEntropyLoss()
        scaler = new_scaler()

        best_val_acc = 0.0
        epochs_no_improve = 0

        for epoch in range(epochs):
            train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
            val_loss, val_acc = evaluate(model, val_loader, criterion)
            print(f"  Epoch {epoch}: train_acc={train_acc:.4f} val_acc={val_acc:.4f}")

            if val_acc > best_val_acc:
                best_val_acc = val_acc
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"  Early stopping at epoch {epoch}")
                    break

        print(f"Fold {fold_num + 1} best_val_acc: {best_val_acc:.4f}")
        fold_accs.append(best_val_acc)

    mean_acc = float(np.mean(fold_accs))
    std_acc = float(np.std(fold_accs))
    print(f"\n=== CV Ergebnis ({k}-fold) ===")
    print(f"Mean val_acc: {mean_acc:.4f}  (+/- {std_acc:.4f})")
    print(f"Einzelne Folds: {[f'{a:.4f}' for a in fold_accs]}")

    return mean_acc, std_acc, fold_accs


def get_top_k_trials(study, k=3):
    """
    Holt die k besten Trials einer Study, sortiert nach trial.value
    (= 'score' aus objective(), nicht nur best_val_acc). Pruned/fehlgeschlagene
    Trials werden ausgeschlossen.
    """
    completed = [t for t in study.trials if t.value is not None]
    completed_sorted = sorted(completed, key=lambda t: t.value, reverse=True)
    return completed_sorted[:k]


def build_model_for_trial(trial, model_type):
    """
    Baut build_model_fn passend zu einem Trial - je nach model_type werden
    unterschiedliche Konstruktor-Argumente gebraucht (siehe hyperparameter_search.py).
    """
    params = trial.params

    if model_type == "ResNet":
        def build():
            return PetResNet_Tunable(
                num_classes=NUM_CLASSES, dropout_rate=params["dropout_rate"],
                num_blocks=params["num_blocks"], base_filters=params["base_filters"], activation=params["activation"],
            ).to(DEVICE)

    elif model_type == "InvertedBottleneck":
        def build():
            return PetInvertedBottleneckCNN(
                num_classes=NUM_CLASSES, dropout_rate=params["dropout_rate"],
                base_filters=params["base_filters"], num_blocks=params["num_blocks"],
                expansion_factor=params["expansion_factor"], activation=params["activation"],
            ).to(DEVICE)

    else:  # "CNN"
        def build():
            return PetCNN_Tunable(
                num_classes=NUM_CLASSES, dropout_rate=params["dropout_rate"],
                pooling_type=params["pooling_type"], num_layers=params["num_layers"],
                base_filters=params["base_filters"], activation=params["activation"],
            ).to(DEVICE)

    return build


def run_cv_confirmation(studies_by_type, base_dataset, train_pool_idx, k=5, top_k=3):
    """
    Führt für die Top-k-Kandidaten aus mehreren Studies (dict: model_type -> study)
    eine CV-Bestätigung durch und gibt eine Ergebnisliste zurück:
    [(trial_number, model_type, mean_acc, std_acc), ...]
    """
    all_candidates = []
    for model_type, study in studies_by_type.items():
        top_trials = get_top_k_trials(study, k=top_k)
        all_candidates += [(t, model_type) for t in top_trials]

    results = []
    for trial, model_type in all_candidates:
        print(f"\n{'='*60}")
        print(f"Kandidat: {model_type} Trial #{trial.number} | Score={trial.value:.4f}")
        print(f"Params: {trial.params}")
        print(f"{'='*60}")

        build_fn = build_model_for_trial(trial, model_type)
        mean_acc, std_acc, fold_accs = cross_validate_candidate(
            base_dataset, train_pool_idx, build_fn, trial.params, k=k,
        )
        results.append((trial.number, model_type, mean_acc, std_acc))

    print(f"\n{'='*60}\nZUSAMMENFASSUNG ALLER KANDIDATEN\n{'='*60}")
    for trial_num, model_type, mean_acc, std_acc in sorted(results, key=lambda r: r[2], reverse=True):
        print(f"{model_type} Trial #{trial_num}: CV mean_acc={mean_acc:.4f} (+/- {std_acc:.4f})")

    return results
