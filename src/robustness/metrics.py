import torch
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
)


def classification_metrics(y_true, y_pred):

    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
    }


def robustness_gap(clean_acc, degraded_acc):
    return float(clean_acc - degraded_acc)


def robustness_ratio(clean_acc, degraded_acc):
    return float(degraded_acc / clean_acc) if clean_acc > 0 else 0.0


def corruption_sensitivity(acc_list):
    acc_list = np.array(acc_list)
    return float(np.max(acc_list) - np.min(acc_list))


def stability_score(acc_list):
    acc_list = np.array(acc_list)
    return float(np.std(acc_list))


def embedding_norm(embeddings):
    embeddings = embeddings.detach() if torch.is_tensor(embeddings) else embeddings
    return float(torch.norm(embeddings, dim=1).mean().item())


def cosine_similarity_matrix(embeddings):
    embeddings = embeddings / (embeddings.norm(dim=1, keepdim=True) + 1e-8)
    return torch.mm(embeddings, embeddings.T)


def full_report(y_true, y_pred, y_score=None, num_classes=None):

    report = classification_metrics(y_true, y_pred)

    if y_score is None:
        return report

    y_true = np.array(y_true)
    y_score = np.array(y_score)

    try:
        if num_classes is None or num_classes == 2:
            if y_score.ndim > 1 and y_score.shape[1] > 1:
                report["roc_auc"] = roc_auc_score(y_true, y_score[:, 1])
            else:
                report["roc_auc"] = None
        else:
            report["roc_auc"] = roc_auc_score(
                y_true,
                y_score,
                multi_class="ovr",
                average="macro"
            )
    except:
        report["roc_auc"] = None

    try:
        report["pr_auc"] = average_precision_score(y_true, y_score)
    except:
        report["pr_auc"] = None

    return report