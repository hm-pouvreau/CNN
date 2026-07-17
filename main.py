"""
main.py
========

Orchestriert die komplette Pipeline:

1. Dataset laden + EDA
2. Optuna-Suche für CNN, ResNet und InvertedBottleneck
3. CV-Bestätigung der Top-Kandidaten je Modelltyp
4. Finales Training der CV-bestätigten besten Modelle
5. Augmentation-Vergleich (mit/ohne Aug.)
6. Metriken + Confusion Matrix fürs beste Modell
7. Speichern von Modellen + besten Hyperparametern

Für die reine "lade meine trainierten Modelle"-Nutzung siehe
load_and_inspect_models.py - das ist das Skript, das man am Ende
tatsächlich ausführen muss, ohne alles neu zu trainieren.
"""

import json

import torch.nn as nn
import torchvision.datasets as datasets

from config import RUN_TAG1, RUN_TAG2, print_device_info
from cross_validation import run_cv_confirmation
from data_utils import (_make_split, get_dataloaders_final, get_val_loader_aug,
                         load_raw_dataset, val_test_transform, load_full_dataset, get_final_loaders, get_test_loader_aug)
from evaluation import (compute_predictions, get_confusion_matrix,
                         print_classification_metrics, top_confusions)
from final_training import get_trial_by_number, train_with_best_params
from hyperparameter_search import run_search
from train_utils import evaluate
from visualization import (plot_class_distribution, plot_confusion_matrix,
                            plot_model_comparison_boxplot,
                            plot_one_sample_per_class,
                            plot_optimization_history_and_importance)


def main():
    print_device_info()

    # 1. Dataset laden + EDA -------------------------------------------------
    dataset = load_raw_dataset()
    class_names = dataset.classes
    print(f"Dataset size: {len(dataset)}")
    print(f"Classes: {len(class_names)}")

    plot_class_distribution(dataset, class_names)
    plot_one_sample_per_class(dataset, class_names)

    # 2. Optuna-Suche für alle drei Modelltypen ------------------------------
    n_trials_per_model = 20  # ein Training dauert ca. 5 min

    study_cnn = run_search("CNN", n_trials=n_trials_per_model, n_warmup_steps=10)
    study_resnet = run_search("ResNet", n_trials=n_trials_per_model, n_warmup_steps=15)
    study_invbneck = run_search("InvertedBottleneck", n_trials=n_trials_per_model, n_warmup_steps=15)

    print("\n" + "═" * 50 + "\nERGEBNIS-ZUSAMMENFASSUNG\n" + "═" * 50)
    print(f"Bester CNN-Trial                : Val Acc = {study_cnn.best_value:.4f}")
    print(f"--> Parameter: {study_cnn.best_params}\n")
    print(f"Bester ResNet-Trial             : Val Acc = {study_resnet.best_value:.4f}")
    print(f"--> Parameter: {study_resnet.best_params}\n")
    print(f"Bester InvertedBottleneck-Trial : Val Acc = {study_invbneck.best_value:.4f}")
    print(f"--> Parameter: {study_invbneck.best_params}\n")

    plot_model_comparison_boxplot({
        "Klassisches CNN": study_cnn,
        "ResNet": study_resnet,
        "InvertedBottleneck": study_invbneck,
    })
    plot_optimization_history_and_importance(study_cnn, title_suffix=" (CNN)", out_path="cnn_history_importance.png")
    plot_optimization_history_and_importance(study_resnet, title_suffix=" (ResNet)", out_path="resnet_history_importance.png")
    plot_optimization_history_and_importance(study_invbneck, title_suffix=" (InvertedBottleneck)", out_path="invbneck_history_importance.png")

    # 3. CV-Bestätigung der Top-3-Kandidaten je Modelltyp --------------------
    base_dataset = load_full_dataset(val_test_transform, download=True)
    train_idx, val_idx, test_idx = _make_split(base_dataset, seed=42)
    train_pool_idx = train_idx + val_idx  # 85% - test_idx bleibt außen vor

    studies_by_type = {"CNN": study_cnn, "ResNet": study_resnet, "InvertedBottleneck": study_invbneck}
    results = run_cv_confirmation(studies_by_type, base_dataset, train_pool_idx, k=5, top_k=3)

    # 4. Finales Training der CV-bestätigten besten Modelle -------------------
    best_per_type = {}
    for model_type in studies_by_type:
        candidates = [r for r in results if r[1] == model_type]
        best_num, _, best_mean, best_std = max(candidates, key=lambda r: r[2])
        best_trial = get_trial_by_number(studies_by_type[model_type], best_num)
        best_per_type[model_type] = best_trial
        print(f"Bester {model_type} nach CV : Trial #{best_num}  mean_acc={best_mean:.4f} (+/- {best_std:.4f})")

    model_cnn, cnn_loss = train_with_best_params(
        best_per_type["CNN"].params, "CNN", RUN_TAG1, checkpoint_path="model_cnn_best.pt")
    model_resnet, resnet_loss = train_with_best_params(
        best_per_type["ResNet"].params, "ResNet", RUN_TAG2, checkpoint_path="model_resnet_best.pt")
    model_invbneck, invbneck_loss = train_with_best_params(
        best_per_type["InvertedBottleneck"].params, "InvertedBottleneck", "invbneck_run",
        checkpoint_path="model_invbneck_best.pt")

    # 5. Augmentation-Vergleich (mit/ohne Aug.) fürs beste CNN -----------------
    val_loader_aug = get_val_loader_aug(batch_size=32, seed=42, train_ratio=0.85)
    train_loader_noaug, val_loader, _ = get_dataloaders_final(
        batch_size=best_per_type["CNN"].params["batch_size"], num_workers=0, AUG_FLAG=False
    )
    model_cnn_noaug, _ = train_with_best_params(
        best_per_type["CNN"].params, "CNN", "cnn_ohne_aug",
        AUG_FLAG=False, checkpoint_path="model_cnn_noaug.pt",
    )

    # Robustheits-Check auf dem Test-Set (clean vs. augmentiert)
    _, _, test_loader, _ = get_final_loaders(batch_size=32, num_workers=0)
    test_loader_aug = get_test_loader_aug(batch_size=32, seed=42)

    criterion = nn.CrossEntropyLoss()
    for name, model in [("model_cnn (mit Aug. trainiert)", model_cnn),
                         ("model_cnn_noaug (ohne Aug. trainiert)", model_cnn_noaug)]:
        _, acc_clean = evaluate(model, test_loader, criterion)
        _, acc_aug = evaluate(model, test_loader_aug, criterion)
        print(f"{name}: clean={acc_clean:.4f}  augmented={acc_aug:.4f}")

    # Metriken + Confusion Matrix auf dem TEST-Set
    all_preds, all_labels = compute_predictions(model_cnn, test_loader)
    print_classification_metrics(all_preds, all_labels, class_names)
    cm = get_confusion_matrix(all_labels, all_preds)
    plot_confusion_matrix(cm, class_names)
    top_confusions(cm, class_names, top_n=10)

    # 7. Modelle + Hyperparameter speichern ---------------------------------
    best_params = {
        "CNN": best_per_type["CNN"].params,
        "ResNet": best_per_type["ResNet"].params,
        "InvertedBottleneck": best_per_type["InvertedBottleneck"].params,
    }
    with open("best_hyperparameters.json", "w") as f:
        json.dump(best_params, f, indent=4)

    print("Gespeicherte Dateien:")
    print("  model_cnn_best.pt")
    print("  model_resnet_best.pt")
    print("  model_invbneck_best.pt")
    print("  model_cnn_noaug.pt")
    print("  best_hyperparameters.json")


if __name__ == "__main__":
    main()
