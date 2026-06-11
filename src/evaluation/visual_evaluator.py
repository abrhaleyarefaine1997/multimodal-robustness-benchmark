import os
import torch
import numpy as np

from src.utils.visualization import (
    plot_training_curves,
    plot_accuracy_curve,
    plot_confusion_matrix,
    plot_tsne,
    plot_pca,
    plot_embedding_norms,
    plot_robustness_gap,
)


def _run_inference(model, loader, device, multimodal=False):
    model.eval()

    all_preds = []
    all_targets = []
    all_embeddings = []

    with torch.no_grad():
        for batch in loader:

            if multimodal:
                x1, x2, y = batch
                x1, x2, y = x1.to(device), x2.to(device), y.to(device)
                logits = model(x1, x2)
                inputs = (x1, x2)
            else:
                x, y = batch
                x, y = x.to(device), y.to(device)
                logits = model(x)
                inputs = x

            preds = torch.argmax(logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

            if hasattr(model, "extract_embeddings"):
                emb = model.extract_embeddings(inputs)
                all_embeddings.append(emb.detach().cpu())

    embeddings = None
    if len(all_embeddings) > 0:
        embeddings = torch.cat(all_embeddings, dim=0)

    return np.array(all_targets), np.array(all_preds), embeddings


def evaluate_training_visuals(model, history, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    plot_training_curves(
        history["train_loss"],
        history["val_loss"],
        os.path.join(save_dir, "loss_curve.png"),
    )

    plot_accuracy_curve(
        history["val_acc"],
        os.path.join(save_dir, "accuracy_curve.png"),
    )


def evaluate_predictions(model, loader, class_names, device, save_dir, multimodal=False):

    y_true, y_pred, _ = _run_inference(model, loader, device, multimodal)

    plot_confusion_matrix(
        y_true,
        y_pred,
        class_names,
        os.path.join(save_dir, "confusion_matrix.png"),
    )


def evaluate_embeddings(model, loader, device, save_dir, multimodal=False):

    y_true, y_pred, embeddings = _run_inference(model, loader, device, multimodal)

    if embeddings is None:
        return

    plot_tsne(
        embeddings,
        y_true,
        os.path.join(save_dir, "tsne.png"),
    )

    plot_pca(
        embeddings,
        y_true,
        os.path.join(save_dir, "pca.png"),
    )

    plot_embedding_norms(
        embeddings,
        os.path.join(save_dir, "embedding_norms.png"),
    )


def evaluate_robustness(clean_acc, degraded_acc, save_dir):

    plot_robustness_gap(
        clean_acc,
        degraded_acc,
        os.path.join(save_dir, "robustness_gap.png"),
    )


def run_full_visual_report(
    model,
    train_loader,
    val_loader,
    history,
    device,
    class_names,
    save_dir,
    multimodal=False,
    clean_loader=None,
    degraded_loader=None,
):

    os.makedirs(save_dir, exist_ok=True)

    evaluate_training_visuals(model, history, save_dir)

    evaluate_predictions(
        model,
        val_loader,
        class_names,
        device,
        save_dir,
        multimodal,
    )

    evaluate_embeddings(
        model,
        val_loader,
        device,
        save_dir,
        multimodal,
    )

    if clean_loader is not None and degraded_loader is not None:
        from src.training.evaluate import evaluate_clean_vs_degraded

        results = evaluate_clean_vs_degraded(
            model,
            clean_loader,
            degraded_loader,
            device,
        )

        evaluate_robustness(
            results["clean"]["accuracy"],
            results["degraded"]["accuracy"],
            save_dir,
        )

        return results

    return None