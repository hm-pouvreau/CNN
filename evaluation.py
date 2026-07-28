"""
evaluation.py
=============

Klassifikations-Metriken: Accuracy, Precision, Recall, F1, Confusion Matrix
und die häufigsten Verwechslungen zwischen Klassen.
"""

import numpy as np
import torch
from sklearn.metrics import (accuracy_score, classification_report,
                              confusion_matrix, f1_score, precision_score,
                              recall_score)

from config import DEVICE


def compute_predictions(model, loader):
    """Läuft einmal über den Loader und sammelt alle Predictions + wahre Labels."""
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            preds = model(images).argmax(1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.numpy())
    return np.array(all_preds), np.array(all_labels)


def print_classification_metrics(all_preds, all_labels, class_names):
    """Printet Accuracy, Precision, Recall, F1 (macro) und den vollen Classification-Report."""
    acc = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
    recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
    f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)

    print(f"Accuracy  : {acc:.4f}")
    print(f"Precision : {precision:.4f} (macro)")
    print(f"Recall    : {recall:.4f} (macro)")
    print(f"F1-Score  : {f1:.4f} (macro)")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

    return {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


def get_confusion_matrix(all_labels, all_preds):
    return confusion_matrix(all_labels, all_preds)


def top_confusions(cm, class_names, top_n=10):
    """Gibt die häufigsten Verwechslungen (True -> Predicted) zurück, Diagonale ausgeschlossen."""
    cm_offdiag = cm.copy()
    np.fill_diagonal(cm_offdiag, 0)
    ranked = np.dstack(np.unravel_index(np.argsort(-cm_offdiag.ravel()), cm_offdiag.shape))[0][:top_n]

    print(f"\nTop {top_n} Verwechslungen (True -> Predicted : Anzahl):")
    confusions = []
    for true_idx, pred_idx in ranked:
        count = cm[true_idx, pred_idx]
        if count > 0:
            print(f"  {class_names[true_idx]:25s} -> {class_names[pred_idx]:25s} : {count}")
            confusions.append((class_names[true_idx], class_names[pred_idx], int(count)))
    return confusions

# ---------------------------------------------------------------------------
# Standalone-Auswertung:  python evaluation.py
# ---------------------------------------------------------------------------
#
# Lädt alle als .pt gespeicherten Modelle und wertet sie auf dem NIE
# GESEHENEN Test-Set aus - einmal clean, einmal augmentiert. Pro Modell
# werden zusätzlich die Hyperparameter aus best_hyperparameters.json und
# der Train-Test-Gap (Overfitting-Indikator) ausgegeben.

if __name__ == "__main__":
    import json
    import os

    from data_utils import get_final_loaders, get_test_loader_aug
    from final_training import load_model

    # (Anzeigename, .pt-Datei, model_type, Key in best_hyperparameters.json,
    #  mit_augmentation_trainiert?)
    # -> das AUG-Flag steuert, mit welchem Train-Loader der Train-Acc-Gap
    #    berechnet wird (fair: noaug-Modell gegen noaug-Trainingsdaten)
    MODELS = [
        ("model_cnn (mit Augmentation)",        "model_cnn_best.pt",     "CNN",                "CNN",                True),
        ("model_resnet",                         "model_resnet_best.pt",  "ResNet",             "ResNet",             True),
        ("model_invbneck (Inverted Bottleneck)", "model_invbneck_best.pt", "InvertedBottleneck", "InvertedBottleneck", True),
        ("model_cnn_noaug (ohne Augmentation)",  "model_cnn_noaug.pt",    "CNN",                "CNN",                False),
    ]

    with open("best_hyperparameters.json") as f:
        best_params = json.load(f)

    # Loader: Train (aug + noaug für den Gap) und Test (clean + augmentiert)
    train_aug_loader,   _, test_loader, class_names = get_final_loaders(batch_size=32, num_workers=0, AUG_FLAG=True)
    train_noaug_loader, _, _,           _           = get_final_loaders(batch_size=32, num_workers=0, AUG_FLAG=False)
    test_loader_aug = get_test_loader_aug(batch_size=32, seed=42)

    print("\n" + "=" * 70)
    print("AUSWERTUNG ALLER GESPEICHERTEN MODELLE AUF DEM TEST-SET")
    print("=" * 70)

    for name, pt_file, model_type, param_key, trained_with_aug in MODELS:
        if not os.path.exists(pt_file):
            print(f"\n[übersprungen] {pt_file} nicht gefunden")
            continue

        params = best_params[param_key]
        model = load_model(pt_file, model_type, params)
        train_loader = train_aug_loader if trained_with_aug else train_noaug_loader

        # Predictions sammeln
        train_preds, train_labels = compute_predictions(model, train_loader)
        preds_clean, labels_clean = compute_predictions(model, test_loader)

        torch.manual_seed(42)   # zufällige Augmentation reproduzierbar machen
        preds_aug, labels_aug = compute_predictions(model, test_loader_aug)

        train_acc = accuracy_score(train_labels, train_preds)
        acc_clean = accuracy_score(labels_clean, preds_clean)
        f1_clean  = f1_score(labels_clean, preds_clean, average="macro", zero_division=0)
        acc_aug   = accuracy_score(labels_aug, preds_aug)

        n_params = sum(p.numel() for p in model.parameters())

        print(f"\n{'-' * 70}")
        print(f"{name}   ({pt_file})")
        print(f"{'-' * 70}")
        print("Hyperparameter:")
        for k, v in params.items():
            print(f"    {k:16s}: {v}")
        print(f"  Parameter (trainierbar) : {n_params:,}")
        print(f"  Train Acc               : {train_acc:.4f}")
        print(f"  Test Acc (clean)        : {acc_clean:.4f}  (f1_macro={f1_clean:.4f})")
        print(f"  Test Acc (augmented)    : {acc_aug:.4f}")
        print(f"  Gap (train - test)      : {train_acc - acc_clean:.4f}")
        print(f"  Drop durch Aug.         : {acc_clean - acc_aug:.4f}")