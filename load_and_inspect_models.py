"""
load_and_inspect_models.py
============================

Das ist der Code, den man ausführen muss, um die bereits trainierten
Modelle zu laden, ohne alles neu zu trainieren. Lädt best_hyperparameters.json,
baut die passenden Architekturen und printet ein paar Eckdaten
(Parameteranzahl, Train/Val-Accuracy, Robustheit gegenüber Augmentation).

Falls du wissen willst, mit welchen Hyperparametern trainiert wurde: einfach
in best_hyperparameters.json reinschauen.
"""

import json

import torch.nn as nn

from data_utils import get_dataloaders_final, get_val_loader_aug, get_final_loaders
from final_training import load_model
from train_utils import evaluate


def main():
    with open("best_hyperparameters.json") as f:
        best_params = json.load(f)

    train_aug_loader, _, test_loader, _ = get_final_loaders(batch_size=32, AUG_FLAG=True)
    train_noaug_loader, _, _, _ = get_final_loaders(batch_size=32, AUG_FLAG=False)
    test_loader_aug = get_test_loader_aug(batch_size=32, seed=42)

    model_cnn = load_model("model_cnn_best.pt", "CNN", best_params["CNN"])
    model_resnet = load_model("model_resnet_best.pt", "ResNet", best_params["ResNet"])
    model_invbneck = load_model("model_invbneck_best.pt", "InvertedBottleneck", best_params["InvertedBottleneck"])
    model_cnn_noaug = load_model("model_cnn_noaug.pt", "CNN", best_params["CNN"])

    criterion = nn.CrossEntropyLoss()
    models_info = [
        ("model_cnn (mit Augmentation)", model_cnn, train_aug_loader),
        ("model_resnet", model_resnet, train_aug_loader),
        ("model_invbneck (Inverted Bottleneck)", model_invbneck, train_aug_loader),
        ("model_cnn_noaug (ohne Augmentation)", model_cnn_noaug, train_noaug_loader),
    ]

    for name, model, train_loader_for_model in models_info:
        n_params = sum(p.numel() for p in model.parameters())
        _, train_acc = evaluate(model, train_loader_for_model, criterion)
        _, val_acc = evaluate(model, test_loader, criterion)
        _, val_acc_aug = evaluate(model, test_loader_aug, criterion)
        print(f"{name}")
        print(f"  Parameter        : {n_params:,}")
        print(f"  Train Acc        : {train_acc:.4f}")
        print(f"  Val Acc (clean)     : {val_acc:.4f}")
        print(f"  Val Acc (augmented) : {val_acc_aug:.4f}")
        print(f"  Gap (train-val)     : {train_acc - val_acc:.4f}")


if __name__ == "__main__":
    main()
