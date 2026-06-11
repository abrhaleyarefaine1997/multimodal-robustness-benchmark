import sys
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.append("/Users/a1234/Documents/myProject/robust-multimodal-representation-learning")

from src.utils.config import load_config
from src.data.eurosat_dataset import get_loaders
from src.models.build_model import build_model
from src.training.build_trainer import build_trainer


def ask_mode():
    while True:
        print("\nSelect training mode")
        print("1 -> single_modal")
        print("2 -> multimodal")
        print("b -> back / exit")

        choice = input("Enter choice: ").strip().lower()

        if choice == "1":
            return "single_modal"
        if choice == "2":
            return "multimodal"
        if choice == "b":
            return None

        print("Invalid choice, try again")


def ask_model(mode):
    while True:
        print("\nSelect model")
        print("b -> back")

        if mode == "single_modal":
            print("1 -> resnet18")
            print("2 -> vit")

            choice = input("Enter choice: ").strip().lower()

            if choice == "1":
                return "resnet18"
            if choice == "2":
                return "vit"
            if choice == "b":
                return None

        elif mode == "multimodal":
            print("1 -> gated_fusion")
            print("⚠️ gnn disabled")

            choice = input("Enter choice: ").strip().lower()

            if choice == "1":
                return "gated_fusion"
            if choice == "b":
                return None

        print("Invalid choice, try again")


def main():

    config = load_config("configs/config.yaml")

    while True:

        mode = ask_mode()
        if mode is None:
            return

        model_type = ask_model(mode)
        if model_type is None:
            continue

        print(f"\nSelected: {mode} | {model_type}")
        confirm = input("Continue? (y/n): ").strip().lower()

        if confirm != "y":
            continue

        config["experiment"]["mode"] = mode
        config["model"]["type"] = model_type

        robustness = config.get("robustness", {}).get("enabled", False)

        train_loader, train_loader_noisy, val_loader, classes = get_loaders(
            data_dir=config["data"]["eurosat"]["path"],
            batch_size=config["data"]["batch_size"],
            img_size=config["data"]["eurosat"]["img_size"],
            seed=config["project"]["seed"],
            mode=mode,
            robustness=robustness,
            modality_dropout=config.get("robustness", {}).get("modality_dropout", False)
        )

        model = build_model(config, num_classes=len(classes))
        trainer = build_trainer(config)

        if train_loader_noisy is not None:
            trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                config=config,
                train_loader_noisy=train_loader_noisy
            )
        else:
            trainer(
                model=model,
                train_loader=train_loader,
                val_loader=val_loader,
                config=config
            )

        again = input("\nRun another experiment? (y/n): ").strip().lower()
        if again != "y":
            break


if __name__ == "__main__":
    main()