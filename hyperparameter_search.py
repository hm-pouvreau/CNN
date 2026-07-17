"""
hyperparameter_search.py
=========================

Optuna-basierte Hyperparameter-Suche für alle drei Modelltypen
(CNN, ResNet, InvertedBottleneck).

Nutzung:

    from hyperparameter_search import run_search

    study_cnn = run_search("CNN", n_trials=20, n_warmup_steps=10)
    study_resnet = run_search("ResNet", n_trials=20, n_warmup_steps=15)
    study_invbneck = run_search("InvertedBottleneck", n_trials=20, n_warmup_steps=15)
"""

from datetime import datetime

import optuna
import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from config import DEVICE, NUM_CLASSES, RUN_TAG
from models import PetCNN_Tunable, PetInvertedBottleneckCNN, PetResNet_Tunable
from train_utils import evaluate, init_weights, new_scaler, set_seed, train_one_epoch
from data_utils import get_search_loaders   

# Early Stopping WÄHREND eines Optuna-Trials:
SEARCH_MAX_EPOCHS = 30   # maximale Epochen pro Trial
SEARCH_PATIENCE = 10    # Abbruch, wenn val_acc so viele Epochen nicht besser wird

# Empfindlichkeit der Overfitting-Strafe bei der Trial-Bewertung:
#   score = best_val_acc - OVERFIT_PENALTY * max(0, train_acc - val_acc)
#   0.0 -> reines val_acc-Ranking | 0.5 -> moderat | 0.8 -> streng (aktuell)
OVERFIT_PENALTY = 0.85


def _build_model_and_hparams(trial, model_type, lr, batch_size, dropout_rate, base_filters, activation):
    """Baut Modell + hparams-Dict passend zum model_type des Trials."""
    if model_type == "ResNet":
        num_blocks = trial.suggest_int('num_blocks', 2, 5)
        model = PetResNet_Tunable(
            num_classes=NUM_CLASSES, dropout_rate=dropout_rate,
            num_blocks=num_blocks, base_filters=base_filters, activation=activation,
        ).to(DEVICE)
        hparams = {"lr": lr, "batch_size": batch_size, "dropout_rate": dropout_rate,
                   "num_blocks": num_blocks, "base_filters": base_filters, "activation": activation, "model_type": model_type}

    elif model_type == "InvertedBottleneck":
        num_blocks = trial.suggest_int('num_blocks', 2, 5)
        expansion_factor = trial.suggest_categorical('expansion_factor', [2, 4, 6])
        model = PetInvertedBottleneckCNN(
            num_classes=NUM_CLASSES, dropout_rate=dropout_rate,
            base_filters=base_filters, num_blocks=num_blocks,
            expansion_factor=expansion_factor, activation=activation,
        ).to(DEVICE)
        hparams = {"lr": lr, "batch_size": batch_size, "dropout_rate": dropout_rate,
                   "num_blocks": num_blocks, "base_filters": base_filters,
                   "expansion_factor": expansion_factor, "activation": activation, "model_type": model_type}

    else:  # "CNN"
        pooling_type = trial.suggest_categorical('pooling_type', ['max', 'avg'])
        num_layers = trial.suggest_int('num_layers', 2, 5)
        model = PetCNN_Tunable(
            num_classes=NUM_CLASSES, dropout_rate=dropout_rate,
            pooling_type=pooling_type, num_layers=num_layers, base_filters=base_filters, activation=activation,
        ).to(DEVICE)
        hparams = {"lr": lr, "batch_size": batch_size, "dropout_rate": dropout_rate,
                   "pooling_type": pooling_type, "num_layers": num_layers,
                   "base_filters": base_filters, "activation": activation, "model_type": model_type}

    return model, hparams


def objective(trial):
    set_seed(42)
    lr = trial.suggest_float('lr', 1e-5, 1e-3)
    batch_size = trial.suggest_categorical('batch_size', [32, 64, 128])
    dropout_rate = trial.suggest_float('dropout_rate', 0.3, 0.7)
    base_filters = trial.suggest_categorical('base_filters', [32, 64, 128])

    model_type = trial.study.user_attrs.get("model_type", "CNN")
    # InvertedBottleneck bekommt relu6 (Original-Design) zur Auswahl,
    # die anderen das normale relu
    if model_type == "InvertedBottleneck":
        activation = trial.suggest_categorical('activation', ['relu6', 'gelu'])
    else:
        activation = trial.suggest_categorical('activation', ['relu', 'gelu'])

    model, hparams_dict = _build_model_and_hparams(
        trial, model_type, lr, batch_size, dropout_rate, base_filters, activation)

    model.apply(init_weights)

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    writer = SummaryWriter(log_dir=f"runs/{model_type}_{RUN_TAG}/{timestamp}_trial_{trial.number}")

    train_loader, val_loader, _ = get_search_loaders(batch_size=batch_size, num_workers=0)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n[{model_type}] Trial {trial.number} | Total parameters: {total_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    scaler = new_scaler()

    best_val_acc = 0.0
    best_train_acc = 0.0
    epochs_no_improve = 0

    for epoch in range(SEARCH_MAX_EPOCHS):
        loss, acc = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
        val_loss, val_acc = evaluate(model, val_loader, criterion)
        print(f"Epoch {epoch}: train_loss={loss:.4f} train_acc={acc:.4f} val_acc={val_acc:.4f}")

        writer.add_scalar("Loss/train", loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Accuracy/train", acc, epoch)
        writer.add_scalar("Accuracy/val", val_acc, epoch)

        trial.report(val_acc, epoch)
        if trial.should_prune():
            writer.close()
            raise optuna.TrialPruned()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_train_acc = acc
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= SEARCH_PATIENCE:
                print(f"Early stopping at epoch {epoch}")
                break

    # Bestes Modell nicht nur nach val_acc wählen, sondern Overfitting bestrafen
    gap = best_train_acc - best_val_acc
    score = best_val_acc - OVERFIT_PENALTY * max(0, gap)
    trial.set_user_attr("gap", gap)

    writer.add_hparams(hparams_dict, {"best_val_acc": best_val_acc, "gap": gap, "score": score})
    writer.close()

    del model, optimizer
    torch.cuda.empty_cache()

    return score


def run_search(model_type, n_trials=20, n_startup_trials=5, n_warmup_steps=10):
    """Erstellt eine Optuna-Study für einen Modelltyp und optimiert sie."""
    print("\n" + "=" * 50 + f"\nSTARTE SUCHE FÜR: {model_type}\n" + "=" * 50)
    study = optuna.create_study(
        direction='maximize',
        pruner=optuna.pruners.MedianPruner(n_startup_trials=n_startup_trials, n_warmup_steps=n_warmup_steps),
    )
    study.set_user_attr("model_type", model_type)
    study.optimize(objective, n_trials=n_trials)
    return study
