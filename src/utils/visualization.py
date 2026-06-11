import os

import matplotlib.pyplot as plt
import numpy as np
import torch

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
)


def save_plot(path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()


def plot_training_curves(train_losses, val_losses, path):
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, linewidth=2, label="Train Loss")
    plt.plot(val_losses, linewidth=2, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.legend()
    plt.grid(True)
    save_plot(path)


def plot_accuracy_curve(val_accs, path):
    plt.figure(figsize=(8, 5))
    plt.plot(val_accs, linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Validation Accuracy")
    plt.grid(True)
    save_plot(path)


def plot_confusion_matrix(y_true, y_pred, class_names, path):
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))

    ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names,
    ).plot(
        ax=ax,
        cmap="Blues",
        xticks_rotation=45,
        colorbar=True,
    )

    plt.title("Confusion Matrix")
    save_plot(path)


def plot_roc_curve(y_true, y_score, path):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f"AUC = {roc_auc:.4f}")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    save_plot(path)


def plot_pr_curve(y_true, y_score, path):
    precision, recall, _ = precision_recall_curve(y_true, y_score)

    plt.figure(figsize=(6, 6))
    plt.plot(recall, precision, linewidth=2)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve")
    save_plot(path)


def plot_robustness_gap(clean_acc, degraded_acc, path):
    plt.figure(figsize=(6, 5))
    plt.bar(
        ["Clean", "Degraded"],
        [clean_acc, degraded_acc]
    )
    plt.ylabel("Accuracy")
    plt.title("Robustness Gap")
    save_plot(path)


def plot_multi_corruption_robustness(acc_dict, path):
    plt.figure(figsize=(8, 5))

    names = list(acc_dict.keys())
    values = list(acc_dict.values())

    plt.plot(
        names,
        values,
        marker="o",
        linewidth=2
    )

    plt.xticks(rotation=45)
    plt.ylabel("Accuracy")
    plt.title("Corruption Robustness")
    plt.grid(True)

    save_plot(path)


def plot_model_comparison(results, path):
    plt.figure(figsize=(8, 5))

    models = list(results.keys())
    scores = list(results.values())

    plt.bar(models, scores)

    plt.ylabel("Accuracy")
    plt.title("Model Comparison")

    save_plot(path)


def plot_tsne(embeddings, labels, path, perplexity=30):
    embeddings = embeddings.detach().cpu().numpy()
    labels = np.asarray(labels)

    reduced = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=42,
    ).fit_transform(embeddings)

    plt.figure(figsize=(8, 6))

    plt.scatter(
        reduced[:, 0],
        reduced[:, 1],
        c=labels,
        s=10,
        cmap="tab10",
    )

    plt.title("t-SNE Embeddings")

    save_plot(path)


def plot_pca(embeddings, labels, path):
    embeddings = embeddings.detach().cpu().numpy()
    labels = np.asarray(labels)

    reduced = PCA(
        n_components=2
    ).fit_transform(embeddings)

    plt.figure(figsize=(8, 6))

    plt.scatter(
        reduced[:, 0],
        reduced[:, 1],
        c=labels,
        s=10,
        cmap="tab10",
    )

    plt.title("PCA Embeddings")

    save_plot(path)

def plot_noise_sensitivity(noise_levels, accuracies, path):
    plt.figure(figsize=(8, 5))

    plt.plot(
        noise_levels,
        accuracies,
        marker="o",
        linewidth=2,
    )

    plt.xlabel("Noise Level")
    plt.ylabel("Accuracy")
    plt.title("Noise Sensitivity")
    plt.grid(True)

    save_plot(path)


def plot_embedding_norms(embeddings, path):
    norms = torch.norm(
        embeddings,
        dim=1
    ).cpu().numpy()

    plt.figure(figsize=(7, 5))

    plt.hist(
        norms,
        bins=30,
    )

    plt.xlabel("Embedding Norm")
    plt.ylabel("Frequency")
    plt.title("Embedding Norm Distribution")

    save_plot(path)