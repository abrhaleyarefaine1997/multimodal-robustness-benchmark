import os
import json
import torch
from datetime import datetime


class ExperimentRunner:
    def __init__(self, name, config=None):
        self.name = name
        self.config = config or {}

        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

        self.base_dir = os.path.join("outputs", "results", name, self.run_id)

        self.ckpt_dir = os.path.join(self.base_dir, "checkpoints")
        self.fig_dir = os.path.join(self.base_dir, "figures")
        self.log_dir = os.path.join(self.base_dir, "logs")

        self.metric_path = os.path.join(self.base_dir, "metrics.json")
        self.config_path = os.path.join(self.base_dir, "config.json")
        self.summary_path = os.path.join(self.base_dir, "summary.json")

        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.fig_dir, exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)

        self.history = {
            "train_loss": [],
            "val_loss": [],
            "val_acc": [],
            "f1": [],
            "precision": [],
            "recall": [],
            "clean_acc": [],
            "degraded_acc": [],
            "robustness_gap": []
        }

        self.best_score = float("-inf")
        self.best_epoch = -1
        self.best_model_path = None
        self.best_metrics = {}

    def log_epoch(self, train_loss, val_loss, metrics, epoch):
        if metrics is None:
            metrics = {}

        if not isinstance(metrics, dict):
            raise TypeError(f"Expected dict, got {type(metrics)}")

        acc = float(metrics.get("accuracy", 0.0))
        f1 = float(metrics.get("f1", 0.0))
        precision = float(metrics.get("precision", 0.0))
        recall = float(metrics.get("recall", 0.0))

        self.history["train_loss"].append(float(train_loss))
        self.history["val_loss"].append(float(val_loss))
        self.history["val_acc"].append(acc)
        self.history["f1"].append(f1)
        self.history["precision"].append(precision)
        self.history["recall"].append(recall)

        if acc > self.best_score:
            self.best_score = acc
            self.best_epoch = epoch
            self.best_metrics = metrics

    def log_robustness(self, clean_acc, degraded_acc, epoch):
        gap = clean_acc - degraded_acc

        self.history["clean_acc"].append(float(clean_acc))
        self.history["degraded_acc"].append(float(degraded_acc))
        self.history["robustness_gap"].append(float(gap))

    def save_model(self, model, name="best_model.pt"):
        path = os.path.join(self.ckpt_dir, name)

        torch.save({
            "model_state_dict": model.state_dict(),
            "config": self.config,
            "best_metrics": self.best_metrics,
            "run_id": self.run_id
        }, path)

        self.best_model_path = path
        return path

    def save_metrics(self):
        with open(self.metric_path, "w") as f:
            json.dump({
                "history": self.history,
                "best_score": self.best_score,
                "best_epoch": self.best_epoch,
                "best_metrics": self.best_metrics
            }, f, indent=4)

    def save_summary(self):
        with open(self.summary_path, "w") as f:
            json.dump({
                "run_id": self.run_id,
                "model": self.config.get("model", {}).get("type"),
                "mode": self.config.get("experiment", {}).get("mode"),
                "best_score": self.best_score,
                "best_epoch": self.best_epoch,
                "best_metrics": self.best_metrics,
                "best_model_path": self.best_model_path
            }, f, indent=4)

    def save_config(self):
        with open(self.config_path, "w") as f:
            json.dump(self.config, f, indent=4)

    def finalize(self):
        self.save_metrics()
        self.save_summary()
        self.save_config()