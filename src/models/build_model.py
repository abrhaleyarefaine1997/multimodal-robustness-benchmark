import torch
import sys
import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning)

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.models.vision_encoder import ResNetEncoder
from src.models.vision_transformer import SimpleViT
from src.models.multimodal_fusion import GatedFusion
from src.models.graph_encoder import GraphEncoder


def build_model(config, num_classes):

    model_type = config["model"]["type"]

    if model_type == "resnet18":
        return ResNetEncoder(
            num_classes=num_classes,
            pretrained=config["model"].get("pretrained", False)
        )

    if model_type == "vit":
        return SimpleViT(
            num_classes=num_classes
        )

    if model_type == "gnn":
        return GraphEncoder(
            in_dim=config["model"].get("in_dim", 64),
            hidden_dim=config["model"].get("hidden_dim", 128),
            out_dim=num_classes
        )

    if model_type == "gated_fusion":
        return GatedFusion(
            img_size=config["data"]["eurosat"]["img_size"],
            num_classes=num_classes,
            hidden_dim=config["model"].get("hidden_dim", 256)  # IMPORTANT FIX
        )

    raise ValueError(f"Unknown model type: {model_type}")