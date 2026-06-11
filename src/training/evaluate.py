import torch
import numpy as np
from src.robustness.metrics import full_report


def _run_model(model, loader, device, multimodal=False):
    model.eval()

    all_preds, all_targets, all_scores = [], [], []

    with torch.no_grad():
        for batch in loader:

            if multimodal:
                x1, x2, y = batch
                x1, x2, y = x1.to(device), x2.to(device), y.to(device)
                logits = model(x1, x2)
            else:
                x, y = batch
                x, y = x.to(device), y.to(device)
                logits = model(x)

            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)

            all_preds.append(preds.cpu().numpy())
            all_targets.append(y.cpu().numpy())
            all_scores.append(probs.cpu().numpy())

    return (
        np.concatenate(all_targets),
        np.concatenate(all_preds),
        np.concatenate(all_scores)
    )


def evaluate_clean_vs_degraded(
    model,
    clean_loader,
    degraded_loader,
    device,
    multimodal=False,
    num_classes=None
):

    clean_true, clean_pred, clean_score = _run_model(
        model, clean_loader, device, multimodal
    )

    deg_true, deg_pred, deg_score = _run_model(
        model, degraded_loader, device, multimodal
    )

    clean_report = full_report(clean_true, clean_pred, clean_score, num_classes=num_classes)
    deg_report = full_report(deg_true, deg_pred, deg_score, num_classes=num_classes)

    clean_acc = clean_report.get("accuracy", 0.0)
    deg_acc = deg_report.get("accuracy", 0.0)

    return {
        "clean": clean_report,
        "degraded": deg_report,
        "robustness": {
            "gap": float(clean_acc - deg_acc),
            "ratio": float(deg_acc / clean_acc) if clean_acc > 0 else 0.0,
        }
    }