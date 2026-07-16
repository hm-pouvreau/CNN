"""
config.py
=========
Zentrale Konfiguration: Device, Run-Tags und globale Konstanten.
Einfach importieren statt in jeder Datei DEVICE etc. neu zu definieren.
"""

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Run-Tag fürs Logging (TensorBoard-Ordnernamen etc.)
RUN_TAG = "Finaler_Run"
RUN_TAG1 = RUN_TAG
RUN_TAG2 = RUN_TAG

NUM_CLASSES = 37
SEED = 42

torch.set_float32_matmul_precision("high")  # Speed-Boost auf Ampere+ GPUs


def print_device_info():
    print(f"CUDA available  : {torch.cuda.is_available()}")
    print(f"Using device    : {DEVICE}")
    if torch.cuda.is_available():
        current_device = torch.cuda.current_device()
        print(torch.cuda.get_device_name(current_device))
