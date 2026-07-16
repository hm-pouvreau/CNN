"""
final_training.py
==================

Finales Training eines Modells mit bestätigten (CV-getesteten) Hyperparametern,
inkl. Early Stopping, Cosine-Annealing-LR-Schedule und Checkpointing.
Außerdem: load_model() zum Rekonstruieren + Laden eines gespeicherten Modells.
"""

from datetime import datetime

import torch
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter

from config import DEVICE, NUM_CLASSES
from models import PetCNN_Tunable, PetInvertedBottleneckCNN, PetResNet_Tunable
from train_utils import count_parameters, evaluate, init_weights, new_scaler, train_one_epoch
from data_utils import get_final_loaders   # statt get_dataloaders_final

FINAL_MAX_EPOCHS = 400   # maximale Epochen
FINAL_PATIENCE = 40    # Early Stopping


def _build_model(model_type, params):
    if model_type == "ResNet":
        return PetResNet_Tunable(
            num_classes=NUM_CLASSES, dropout_rate=params["dropout_rate"],
            num_blocks=params["num_blocks"], base_filters=params["base_filters"], activation=params["activation"],
        ).to(DEVICE)
    if model_type == "InvertedBottleneck":
        return PetInvertedBottleneckCNN(
            num_classes=NUM_CLASSES, dropout_rate=params["dropout_rate"],
            base_filters=params["base_filters"], num_blocks=params["num_blocks"], activation=params["activation"],
            expansion_factor=params["expansion_factor"],
        ).to(DEVICE)
    return PetCNN_Tunable(
        num_classes=NUM_CLASSES, dropout_rate=params["dropout_rate"],
        pooling_type=params["pooling_type"], num_layers=params["num_layers"], activation=params["activation"],
        base_filters=params["base_filters"],
    ).to(DEVICE)


def train_with_best_params(best_params, model_type, run_tag, train_loader=None,
                            monitor_loader=None, test_loader=None,
                            max_epochs=FINAL_MAX_EPOCHS, patience=FINAL_PATIENCE,
                            AUG_FLAG=True, monitor_val_ratio=0.1,
                            checkpoint_path="best_model_final.pt"):
    print(f"Using device: {DEVICE}")
    print(f"Trainiere mit best_params: {best_params}")

    if train_loader is None or monitor_loader is None or test_loader is None:
        train_loader, monitor_loader, test_loader, _ = get_final_loaders(
            batch_size=best_params["batch_size"], num_workers=0,
            AUG_FLAG=AUG_FLAG, monitor_val_ratio=monitor_val_ratio,
        )

    model = _build_model(model_type, best_params)
    model.apply(init_weights)
    print(f"Total parameters: {count_parameters(model):,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=best_params["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    criterion = nn.CrossEntropyLoss()
    scaler = new_scaler()

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    writer = SummaryWriter(log_dir=f"runs/final/{timestamp}_{run_tag}")

    best_monitor_acc = 0.0
    best_monitor_loss = float("inf")
    epochs_no_improve = 0

    for epoch in range(max_epochs):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, scaler)
        scheduler.step()

        if monitor_loader is not None:
            monitor_loss, monitor_acc = evaluate(model, monitor_loader, criterion)
            print(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
                  f"| monitor_loss={monitor_loss:.4f} monitor_acc={monitor_acc:.4f}")

            writer.add_scalar("Loss/monitor", monitor_loss, epoch)
            writer.add_scalar("Accuracy/monitor", monitor_acc, epoch)

            if monitor_acc > best_monitor_acc:
                best_monitor_acc = monitor_acc
                best_monitor_loss = monitor_loss
                epochs_no_improve = 0
                torch.save(model.state_dict(), checkpoint_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"\nEarly stopping at epoch {epoch}")
                    break
        else:
            # Kein Monitor-Split (monitor_val_ratio=0): feste Epochenzahl
            print(f"Epoch {epoch}: train_loss={train_loss:.4f} train_acc={train_acc:.4f}")
            torch.save(model.state_dict(), checkpoint_path)

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Accuracy/train", train_acc, epoch)
        writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)

    writer.add_hparams({k: v for k, v in best_params.items()}, {"best_monitor_loss": best_monitor_loss})
    writer.close()

    # Bester Checkpoint laden - und erst JETZT das nie gesehene Test-Set anfassen
    model.load_state_dict(torch.load(checkpoint_path))
    test_loss, test_acc = evaluate(model, test_loader, criterion)
    print(f"\nBester Monitor-Loss : {best_monitor_loss:.4f}")
    print(f"Test Loss  (unseen) : {test_loss:.4f}")
    print(f"Test Acc   (unseen) : {test_acc:.4f}")

    return model, test_acc     # gibt jetzt test_acc statt val_loss zurück!


def get_trial_by_number(study, number):
    for t in study.trials:
        if t.number == number:
            return t
    raise ValueError(f"Trial {number} nicht gefunden")


def load_model(path, model_type, params):
    """Rekonstruiert die Architektur aus den gespeicherten Hyperparametern und lädt die Gewichte."""
    model = _build_model(model_type, params)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()
    return model
