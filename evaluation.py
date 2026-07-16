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
