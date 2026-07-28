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

# ---------------------------------------------------------------------------
# Benchmark / Profiling:  python train_utils.py
# ---------------------------------------------------------------------------
#
# Trainiert 10 Epochen mit dem festen PetCNN-Baseline und misst detailliert,
# wohin die Zeit geht: Datenladen, GPU-Transfer, Forward, Backward,
# Optimizer-Step, Metrik. Live-Ausgabe pro Batch + Zusammenfassung pro Epoche.
#
# Zum Optimieren: eine Zahl im KONFIG-Block ändern, erneut laufen lassen,
# "Bilder/s" vergleichen -> schnellste Konfiguration finden.

if __name__ == "__main__":
    import time
    import torch
    from torch.utils.data import DataLoader, Subset

    from config import DEVICE
    from models import PetCNN
    from data_utils import load_full_dataset, _make_split, train_transform

    # ===================== HIER DREHEN =====================
    BATCH_SIZE   = 128
    NUM_WORKERS  = 8        # 0, 2, 4, 8 ... ausprobieren
    USE_COMPILE  = False    # torch.compile an/aus
    NUM_EPOCHS   = 5
    MAX_BATCHES  = None     # None = ganze Epoche, oder z.B. 30 zum schnell Testen
    LIVE_EVERY   = 10       # alle N Batches eine Live-Zeile printen
    # =======================================================

    print(f"Device      : {DEVICE}")
    print(f"batch_size  : {BATCH_SIZE} | num_workers: {NUM_WORKERS} | "
          f"compile: {USE_COMPILE} | epochs: {NUM_EPOCHS}")
    print("=" * 70)

    # --- Daten ---
    set_seed(42)
    base = load_full_dataset(train_transform, download=True)
    train_idx, _, _ = _make_split(base, seed=42)
    loader = DataLoader(
        Subset(base, train_idx), batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True,
        persistent_workers=(NUM_WORKERS > 0),
    )

    # --- Modell ---
    model = PetCNN(num_classes=37).to(DEVICE)
    
    if USE_COMPILE:
        print("Model Compiling!")
        start = time.time()
        model = torch.compile(model)
        end = time.time()
        print("Model Compiling needs: ", start-end, " Seconds")
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    scaler = new_scaler()

    def sync():
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()

    # --- Warmup (CUDA-Init + compile passieren hier, nicht in der Messung) ---
    print("Warmup (1 Batch)...")
    model.train()
    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type="cuda"):
            loss = criterion(model(images), labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        break
    sync()
    print("Warmup fertig.\n")

    # --- Sammler über alle Epochen (für Zusammenfassung) ---
    epoch_totals = []          # Gesamtzeit pro Epoche
    epoch_imgs_per_s = []      # Durchsatz pro Epoche

    for epoch in range(NUM_EPOCHS):
        model.train()
        # Phasen-Timer für diese Epoche
        t = {"data": 0.0, "transfer": 0.0, "forward": 0.0,
             "backward": 0.0, "optim": 0.0, "metric": 0.0}
        n_batches = 0
        total_correct = 0
        total_samples = 0

        print(f"--- Epoche {epoch+1}/{NUM_EPOCHS} ---")
        epoch_start = time.time()
        t_mark = time.time()   # Startmarke Datenladen

        for images, labels in loader:
            # 1. Datenladen (Wartezeit auf den Loader)
            dt_data = time.time() - t_mark
            t["data"] += dt_data

            # 2. Transfer CPU -> GPU
            sync(); t0 = time.time()
            images = images.to(DEVICE, non_blocking=True)
            labels = labels.to(DEVICE, non_blocking=True)
            sync(); dt_transfer = time.time() - t0
            t["transfer"] += dt_transfer

            # 3. Forward
            t0 = time.time()
            optimizer.zero_grad(set_to_none=True)
            with autocast(device_type="cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            sync(); dt_fwd = time.time() - t0
            t["forward"] += dt_fwd

            # 4. Backward
            t0 = time.time()
            scaler.scale(loss).backward()
            sync(); dt_bwd = time.time() - t0
            t["backward"] += dt_bwd

            # 5. Optimizer-Step
            t0 = time.time()
            scaler.step(optimizer)
            scaler.update()
            sync(); dt_optim = time.time() - t0
            t["optim"] += dt_optim

            # 6. Metrik (accuracy)
            t0 = time.time()
            total_correct += (outputs.argmax(1) == labels).sum().item()
            total_samples += labels.size(0)
            dt_metric = time.time() - t0
            t["metric"] += dt_metric

            n_batches += 1

            # Live-Ausgabe alle LIVE_EVERY Batches
            if n_batches % LIVE_EVERY == 0:
                print(f"  Batch {n_batches:4d} | "
                      f"data {dt_data*1000:5.1f} | transfer {dt_transfer*1000:4.1f} | "
                      f"fwd {dt_fwd*1000:5.1f} | bwd {dt_bwd*1000:5.1f} | "
                      f"optim {dt_optim*1000:4.1f} | metric {dt_metric*1000:4.1f}  (ms)")

            if MAX_BATCHES and n_batches >= MAX_BATCHES:
                break

            t_mark = time.time()   # Marke fürs nächste Datenladen

        total = time.time() - epoch_start
        imgs_per_s = total_samples / total
        epoch_totals.append(total)
        epoch_imgs_per_s.append(imgs_per_s)

        # Epochen-Zusammenfassung
        print(f"  {'.'*60}")
        print(f"  Epoche {epoch+1} fertig: {total:6.2f}s  ({imgs_per_s:6.0f} Bilder/s)  "
              f"train_acc={total_correct/total_samples:.4f}")
        for phase in ["data", "transfer", "forward", "backward", "optim", "metric"]:
            print(f"     {phase:9s}: {t[phase]:6.2f}s  ({100*t[phase]/total:4.1f} %)")
        print()

    # --- Gesamt-Zusammenfassung über alle Epochen ---
    print("=" * 70)
    print("ZUSAMMENFASSUNG ÜBER ALLE EPOCHEN")
    print("=" * 70)
    for i, (tot, ips) in enumerate(zip(epoch_totals, epoch_imgs_per_s)):
        marker = "  (Warmup-Effekte)" if i == 0 else ""
        print(f"  Epoche {i+1:2d}: {tot:6.2f}s   {ips:6.0f} Bilder/s{marker}")

    # Durchschnitt OHNE die erste Epoche (die ist durch Caching/Warmup verzerrt)
    if len(epoch_totals) > 1:
        avg_tot = sum(epoch_totals[1:]) / len(epoch_totals[1:])
        avg_ips = sum(epoch_imgs_per_s[1:]) / len(epoch_imgs_per_s[1:])
        print(f"  {'-'*50}")
        print(f"  Schnitt (Ep. 2-{NUM_EPOCHS}): {avg_tot:6.2f}s   {avg_ips:6.0f} Bilder/s")
        print(f"  -> diesen Wert zum Vergleichen verschiedener Konfigs nehmen")