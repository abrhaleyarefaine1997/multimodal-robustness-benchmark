import torch
import torch.nn as nn
from tqdm import tqdm

from src.utils.logger import get_logger
from src.utils.helpers import set_seed, get_device
from experiments.experiment_manager import ExperimentRunner
from src.evaluation.visual_evaluator import (
    evaluate_training_visuals,
    evaluate_robustness
)
from src.robustness.metrics import full_report
from src.training.evaluate import evaluate_clean_vs_degraded


def train_one_epoch(model, loader, optimizer, criterion, device, max_batches=None):
    model.train()
    total_loss = 0.0

    for i, (x, y) in enumerate(tqdm(loader, leave=False)):

        if max_batches is not None and i >= max_batches:
            break

        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        preds = model(x)
        loss = criterion(preds, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    steps = min(len(loader), max_batches or len(loader))
    return total_loss / max(1, steps)


def evaluate(model, loader, criterion, device):
    model.eval()

    all_preds = []
    all_targets = []
    loss_total = 0.0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)

            preds = model(x)
            loss = criterion(preds, y)

            loss_total += loss.item()

            preds_labels = torch.argmax(preds, dim=1)

            all_preds.extend(preds_labels.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    report = full_report(all_targets, all_preds)
    return loss_total / len(loader), report


def train(model, train_loader, val_loader, config):

    set_seed(config["project"]["seed"])
    device = get_device(config["training"]["device"])

    exp = ExperimentRunner(
        name=config["experiment"]["name"],
        config=config
    )

    logger = get_logger("train_single_modal")

    model = model.to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["lr"],
        weight_decay=config["training"]["weight_decay"]
    )

    criterion = nn.CrossEntropyLoss()

    best_score = float("-inf")
    best_epoch = -1

    max_batches = config["training"].get("max_batches_per_epoch")
    robustness_enabled = config.get("evaluation", {}).get("robustness", False)

    for epoch in range(config["training"]["epochs"]):

        train_loss = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            max_batches=max_batches
        )

        val_loss, metrics = evaluate(model, val_loader, criterion, device)

        exp.log_epoch(train_loss, val_loss, metrics, epoch)

        acc = metrics.get("accuracy", 0.0)

        logger.info(f"Epoch {epoch+1}/{config['training']['epochs']}")
        logger.info(f"Train Loss: {train_loss:.4f}")
        logger.info(f"Val Loss: {val_loss:.4f}")
        logger.info(
            f"Val Acc: {acc:.4f} | "
            f"F1: {metrics.get('f1', 0.0):.4f} | "
            f"Precision: {metrics.get('precision', 0.0):.4f} | "
            f"Recall: {metrics.get('recall', 0.0):.4f}"
        )

        if acc > best_score:
            best_score = acc
            best_epoch = epoch

            if config["experiment"]["save_best_only"]:
                exp.save_model(model, "best_model.pt")

    exp.save_metrics()
    exp.save_summary()
    exp.save_config()

    logger.info(f"Best Val Acc: {best_score:.4f} at epoch {best_epoch+1}")

    if config["evaluation"]["visualization"]:

        evaluate_training_visuals(
            model=model,
            history=exp.history,
            save_dir=exp.fig_dir
        )

        if robustness_enabled:

            results = evaluate_clean_vs_degraded(
                model=model,
                clean_loader=val_loader,
                degraded_loader=val_loader,
                device=device
            )

            evaluate_robustness(
                clean_acc=results["clean"]["accuracy"],
                degraded_acc=results["degraded"]["accuracy"],
                save_dir=exp.fig_dir
            )

    return model