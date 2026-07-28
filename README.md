# Pet CNN – Hyperparameter Optimization

Aufgeteiltes Projekt aus dem ursprünglichen Notebook-Skript. Jede Datei hat
genau eine Verantwortlichkeit, damit man Dinge einzeln importieren/testen
kann, statt ein 900-Zeilen-Skript von oben nach unten laufen zu lassen.

## Dateistruktur

| Datei                        | Inhalt |
|-------------------------------|--------|
| `config.py`                   | Device, Seeds, Run-Tags |
| `data_utils.py`                | Transforms, Dataset laden, Splits (70/15/15 & 85/15), DataLoader |
| `models.py`                    | `PetCNN`, `PetCNN_Tunable`, `PetResNet_Tunable`, **`PetInvertedBottleneckCNN`** (neu) |
| `train_utils.py`               | `train_one_epoch`, `evaluate`, `init_weights`, `set_seed`, `count_parameters` |
| `hyperparameter_search.py`     | Optuna `objective()` + `run_search()` für alle drei Modelltypen |
| `cross_validation.py`          | k-fold CV zur Bestätigung der Top-Kandidaten aus der Suche |
| `final_training.py`            | Finales Training mit CosineAnnealing-LR + `load_model()` |
| `evaluation.py`                 | Accuracy/Precision/Recall/F1, Confusion Matrix, Top-Verwechslungen |
| `visualization.py`             | Alle Plots (Klassenverteilung, Boxplots, Optuna-History, Confusion Matrix) |
| `main.py`                       | Orchestriert die komplette Pipeline (1:1-Ersatz fürs alte Skript) |
| `load_and_inspect_models.py`   | Lädt nur die gespeicherten `.pt`-Modelle + `best_hyperparameters.json` – kein Neu-Training nötig |

## Neues Modell: Inverted-Bottleneck-CNN

`PetInvertedBottleneckCNN` in `models.py` nutzt MBConv-Blöcke
(MobileNetV2/EfficientNet-Stil) statt normaler oder Residual-Convolutions:

```
Input (in_channels)
   │
   ▼
1x1 Conv – Expansion (in_channels → in_channels * expansion_factor)
   │
   ▼
3x3 Depthwise Conv (ein Filter pro Channel, günstig)
   │
   ▼
1x1 Conv – Projektion (→ out_channels, KEINE Aktivierung: "linear bottleneck")
   │
   ▼
 (+ Input, falls stride==1 und in_channels==out_channels)
```

Anders als bei `ResidualBlock` (dort läuft die 3x3-Convolution direkt in der
Ziel-Channelzahl) wird hier zuerst in eine BREITE Zwischenrepräsentation
expandiert, die räumliche Verarbeitung passiert günstig per Depthwise Conv,
und erst danach wird wieder komprimiert. Das reduziert die Parameterzahl/FLOPs
bei vergleichbarer Tiefe spürbar (siehe Parametervergleich unten).

Ist per Optuna genauso tunbar wie CNN/ResNet: `lr`, `batch_size`,
`dropout_rate`, `base_filters`, `num_blocks`, `expansion_factor`
(`model_type="InvertedBottleneck"` in der Study).

### Kurzer Parametervergleich (base_filters=16, ~3-4 Blöcke)

Ist Quatsch, das stimmt so nicht wirklich
```
InvertedBottleneck   params=153,301
CNN_Tunable          params= 98,677
ResNet_Tunable       params=101,285
```

(Bei größeren `base_filters`/`expansion_factor` verschiebt sich das Bild -
einfach in `hyperparameter_search.py` mitlaufen lassen und über
`plot_model_comparison_boxplot` vergleichen.)

## Ausführen

```bash
pip install torch torchvision optuna scikit-learn matplotlib seaborn pandas tensorboard

python main.py                     # komplette Pipeline (Suche + CV + finales Training)
python load_and_inspect_models.py  # nur gespeicherte Modelle laden & auswerten
```

`main.py` trainiert real – das dauert (wie im Original) mehrere Stunden für
alle drei Modelltypen. Für einzelne Schritte einfach die jeweiligen
Funktionen direkt importieren, z.B.:

```python
from hyperparameter_search import run_search
study_invbneck = run_search("InvertedBottleneck", n_trials=20, n_warmup_steps=15)
```

```python
nohup python -u main.py > logs/training.log 2>&1 &
ps aux | grep main.py

tail -f logs/training.log        # live mitlesen, beenden mit Strg+C
                            # (Strg+C beendet nur tail, NICHT dein Training!)

tail -n 50 training.log     # nur die letzten 50 Zeilen
grep "Epoch" training.log | tail -20   # letzte 20 Epochen-Zeilen
grep -i "error\|traceback" training.log  # nach Fehlern suchen

ps aux | grep main.py       # läuft es noch?
kill 12345                  # sauber beenden (PID einsetzen)
```

## Todos
### Performance-Optimierung
- [ ] **Data Loading beschleunigen:** `num_workers` im `DataLoader` hochschrauben (und `persistent_workers=True` sowie `pin_memory=True` aktivieren)
- [ ] **Hardware voll auslasten:** `batch_size` hochschrauben (über Optuna größere Werte wie 128 oder 256 testen, solange der VRAM reicht)
- [ ] **Modell kompilieren:** `torch.compile` zum Laufen bringen oder die Alternativen (Channels Last) final einbauen

### Accuracy-Verbesserung
- [ ] **Regularisierung verstärken:** `dropout_rate` erhöhen (höhere Werte im Optuna-Suchraum ausprobieren, um Overfitting zu reduzieren)
- [ ] **Datensatz erweitern:** Mehr Daten-Augmentierung hinzufügen (z. B. stärkere Random-Transforms bei den Bildern)

### Vergleiche & Experimente
- [ ] **Baseline-Vergleich:** Aktuelles Modell mit einem CNN vergleichen, das komplett *ohne* Augmentierung trainiert wurde
- [ ] **Augmentierungs-Matrix erstellen:** Systematischen Dreier-Vergleich durchführen und evaluieren:
  - [ ] CNN ohne Augmentierung
  - [ ] CNN mit mittlerer Augmentierung
  - [ ] CNN mit starker/viel Augmentierung

### 
- [ ] learningsrate Range Test pytorch (fällt dann aus Hyperparameter Tuning raus ) 