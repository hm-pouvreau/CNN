"""
visualization.py
=================

Alle Plots: Klassenverteilung, Beispielbilder, Trial-Boxplots,
Optimization-History, Hyperparameter-Importance, Confusion Matrix.

Jede Funktion speichert direkt als PNG (kein plt.show(), da meist headless
ausgeführt) und schließt die Figure danach, damit sich keine offenen
Figures im Speicher ansammeln.
"""

from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import optuna
import pandas as pd
import seaborn as sns


def plot_class_distribution(dataset, class_names, out_path="plots/class_distribution.png"):
    labels = [dataset[i][1] for i in range(len(dataset))]
    class_counts = Counter(labels)

    plt.figure(figsize=(15, 4))
    plt.bar(class_names, [class_counts[i] for i in range(len(class_names))])
    plt.xticks(rotation=90, fontsize=7)
    plt.title("Class Distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

    print(f"Total samples      : {len(dataset)}")
    print(f"Number of classes  : {len(class_names)}")
    print(f"Min per class      : {min(class_counts.values())}")
    print(f"Max per class      : {max(class_counts.values())}")


def plot_one_sample_per_class(dataset, class_names, out_path="plots/samples_per_class.png"):
    fig, axes = plt.subplots(5, 8, figsize=(16, 10))
    shown = {}
    for img, label in dataset:
        if label not in shown:
            shown[label] = img
        if len(shown) == len(class_names):
            break

    for ax, (label, img) in zip(axes.flat, shown.items()):
        img_np = img.permute(1, 2, 0).numpy()
        img_np = (img_np - img_np.min()) / (img_np.max() - img_np.min())
        ax.imshow(img_np)
        ax.set_title(class_names[label], fontsize=6)
        ax.axis("off")

    plt.suptitle("One Sample per Class")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_model_comparison_boxplot(studies_by_type, out_path="plots/model_comparison_boxplot.png"):
    """studies_by_type: dict {label: optuna.Study}, z.B. {'Klassisches CNN': study_cnn, ...}"""
    frames = []
    for label, study in studies_by_type.items():
        df = study.trials_dataframe()
        df["Modell"] = label
        frames.append(df[["value", "Modell"]])

    combined = pd.concat(frames).dropna()
    sns.boxplot(data=combined, x="Modell", y="value")
    plt.ylabel("Validation Accuracy")
    plt.xlabel("")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_optimization_history_and_importance(study, title_suffix="", out_path="plots/optuna_history_importance.png"):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    df = study.trials_dataframe().sort_values("number")

    axes[0].plot(df["number"], df["value"], marker="o", linestyle="--", color="steelblue")
    axes[0].set_title(f"Optimization History{title_suffix}")
    axes[0].set_xlabel("Trial")
    axes[0].set_ylabel("Val Accuracy")

    importances = optuna.importance.get_param_importances(study)
    axes[1].barh(list(importances.keys()), list(importances.values()), color="steelblue")
    axes[1].set_title("Hyperparameter Importance")
    axes[1].set_xlabel("Importance Score")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_param_boxplots(df, columns, out_path="param_boxplots.png"):
    """df: DataFrame mit Spalte 'Val_Acc' + den zu untersuchenden Hyperparameter-Spalten."""
    fig, axes = plt.subplots(1, len(columns), figsize=(14, 4))
    if len(columns) == 1:
        axes = [axes]

    for ax, col in zip(axes, columns):
        df.boxplot(column='Val_Acc', by=col, ax=ax)
        ax.set_title(f'Val Acc by {col}')
        ax.set_xlabel(col)
        ax.set_ylabel('Val Accuracy')

    plt.suptitle('')
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def plot_confusion_matrix(cm, class_names, out_path="plots/confusion_matrix.png"):
    plt.figure(figsize=(16, 14))
    plt.imshow(cm, cmap='Blues')
    plt.colorbar()
    plt.xticks(range(len(class_names)), class_names, rotation=90, fontsize=6)
    plt.yticks(range(len(class_names)), class_names, fontsize=6)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
