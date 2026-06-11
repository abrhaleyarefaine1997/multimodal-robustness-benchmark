import torch
import torch.nn as nn
from tqdm import tqdm

from src.utils.helpers import set_seed, get_device
from src.utils.logger import get_logger
from experiments.experiment_manager import ExperimentRunner
from src.robustness.metrics import full_report
from src.evaluation.visual_evaluator import evaluate_training_visuals
from src.training.evaluate import evaluate_clean_vs_degraded


def train_one_epoch(
    model,
    loader,
    optimizer,
    criterion,
    device,
    mode,
    max_batches=None
):
    model.train()
    total_loss = 0.0

    for i, batch in enumerate(tqdm(loader, leave=False)):

        if max_batches is not None and i >= max_batches:
            break

        optimizer.zero_grad()

        if mode == "single_modal":
            x, y = batch
            x, y = x.to(device), y.to(device)
            preds = model(x)

        elif mode == "multimodal":
            x1, x2, y = batch
            x1, x2, y = x1.to(device), x2.to(device), y.to(device)
            preds = model(x1, x2)

        elif mode == "graph":
            x, adj, y = batch
            x, adj, y = x.to(device), adj.to(device), y.to(device)
            preds = model((x, adj))

        else:
            raise ValueError(f"Unknown mode: {mode}")

        loss = criterion(preds, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    steps = min(len(loader), max_batches or len(loader))
    return total_loss / max(1, steps)


def evaluate(model, loader, criterion, device, mode):
    model.eval()

    all_preds = []
    all_targets = []
    loss_total = 0.0

    with torch.no_grad():

        for batch in loader:

            if mode == "single_modal":
                x, y = batch
                x, y = x.to(device), y.to(device)
                preds = model(x)

            elif mode == "multimodal":
                x1, x2, y = batch
                x1, x2, y = x1.to(device), x2.to(device), y.to(device)
                preds = model(x1, x2)

            elif mode == "graph":
                x, adj, y = batch
                x, adj, y = x.to(device), adj.to(device), y.to(device)
                preds = model((x, adj))

            else:
                raise ValueError(f"Unknown mode: {mode}")

            loss = criterion(preds, y)
            loss_total += loss.item()

            preds_labels = torch.argmax(preds, dim=1)

            all_preds.extend(preds_labels.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    metrics = full_report(all_targets, all_preds)
    return loss_total / max(1, len(loader)), metrics


def train(
    model,
    train_loader,
    val_loader,
    config,
    train_loader_noisy=None,
    val_loader_clean=None,
    val_loader_degraded=None
):

    set_seed(config["project"]["seed"])
    device = get_device(config["training"]["device"])

    mode = config["experiment"]["mode"]

    exp = ExperimentRunner(
        name=config["experiment"]["name"],
        config=config
    )

    logger = get_logger(f"train_{mode}")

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

    for epoch in range(config["training"]["epochs"]):

        active_loader = train_loader_noisy if train_loader_noisy is not None else train_loader

        train_loss = train_one_epoch(
            model,
            active_loader,
            optimizer,
            criterion,
            device,
            mode,
            max_batches=max_batches
        )

        val_loss, metrics = evaluate(
            model,
            val_loader,
            criterion,
            device,
            mode
        )

        exp.log_epoch(
            train_loss,
            val_loss,
            metrics,
            epoch
        )

        acc = metrics.get("accuracy", 0.0)

        logger.info(f"Epoch {epoch+1}/{config['training']['epochs']}")
        logger.info(f"Train Loss: {train_loss:.4f}")
        logger.info(f"Val Loss: {val_loss:.4f}")
        logger.info(f"Val Acc: {acc:.4f}")

        if acc > best_score:
            best_score = acc
            best_epoch = epoch

            if config["experiment"]["save_best_only"]:
                exp.save_model(model, "best_model.pt")

    exp.save_metrics()
    exp.save_summary()
    exp.save_config()

    logger.info(f"Best Val Acc: {best_score:.4f} at epoch {best_epoch + 1}")

    if config["evaluation"]["visualization"]:
        evaluate_training_visuals(
            model=model,
            history=exp.history,
            save_dir=exp.fig_dir
        )

    if val_loader_clean is not None and val_loader_degraded is not None:
        return evaluate_clean_vs_degraded(
            model,
            val_loader_clean,
            val_loader_degraded,
            device
        )

    return model