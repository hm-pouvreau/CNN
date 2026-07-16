"""
train_utils.py
==============

Kleine, wiederverwendbare Trainings-Bausteine:

- train_one_epoch() / evaluate()   Trainings- und Eval-Loop für eine Epoche
- init_weights()                   Kaiming-Initialisierung
- set_seed()                       Reproduzierbarkeit
- count_parameters()               Anzahl trainierbarer Parameter
- new_scaler()                     frischer GradScaler für AMP
"""

import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.init as init
from torch.amp import GradScaler, autocast

from config import DEVICE


def train_one_epoch(model, loader, optimizer, criterion, scaler):
    model.train()
    total_loss, correct = 0, 0
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)

        with autocast(device_type="cuda"):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()
        correct += (outputs.argmax(1) == labels).sum().item()
    return total_loss / len(loader), correct / len(loader.dataset)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss, correct = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(DEVICE), labels.to(DEVICE)
            outputs = model(images)
            total_loss += criterion(outputs, labels).item()
            correct += (outputs.argmax(1) == labels).sum().item()
    return total_loss / len(loader), correct / len(loader.dataset)


def init_weights(m):
    """Kaiming-Initialisierung für Conv2d/Linear Layer (model.apply(init_weights))."""
    if isinstance(m, nn.Conv2d):
        init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
        if m.bias is not None:
            init.zeros_(m.bias)
    elif isinstance(m, nn.Linear):
        init.kaiming_normal_(m.weight)
        init.zeros_(m.bias)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def count_parameters(model):
    """Gibt die Anzahl trainierbarer Parameter zurück."""
    return sum(p.numel() for p in model.parameters())


def new_scaler():
    """Erstellt einen frischen GradScaler (einmal pro Training/Trial aufrufen)."""
    return GradScaler()
