from src.training.train_single_modal import train as train_single
from src.training.train_multimodal import train as train_multi


def build_trainer(config):
    mode = config["experiment"]["mode"]

    if mode == "single_modal":
        return train_single

    if mode == "multimodal":
        return train_multi

    raise ValueError(f"Unknown training mode: {mode}")