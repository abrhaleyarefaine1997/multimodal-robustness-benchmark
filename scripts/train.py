import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.append("/Users/a1234/Documents/myProject/robust-multimodal-representation-learning")

from src.utils.config import load_config
from src.data.eurosat_dataset import get_loaders
from src.models.build_model import build_model
from src.training.build_trainer import build_trainer


def main():

    config = load_config("configs/config.yaml")

    mode = config["experiment"]["mode"]
    robustness = config.get("robustness", {}).get("enabled", False)
    modality_dropout = config.get("robustness", {}).get("modality_dropout", False)

    train_loader, train_loader_noisy, val_loader, classes = get_loaders(
        data_dir=config["data"]["eurosat"]["path"],
        batch_size=config["data"]["batch_size"],
        img_size=config["data"]["eurosat"]["img_size"],
        seed=config["project"]["seed"],
        mode=mode,
        robustness=robustness,
        modality_dropout=modality_dropout
    )

    model = build_model(
        config=config,
        num_classes=len(classes)
    )

    trainer = build_trainer(config)

    trainer_kwargs = {
        "model": model,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "config": config
    }

    if train_loader_noisy is not None:
        trainer_kwargs["train_loader_noisy"] = train_loader_noisy

    trainer(**trainer_kwargs)


if __name__ == "__main__":
    main()