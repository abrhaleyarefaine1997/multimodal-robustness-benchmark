import torch
from src.models.multimodal_fusion import GatedFusion
from experiments.experiment_manager import ExperimentRunner

exp = ExperimentRunner("fusion_test")

model = GatedFusion(dim=128, num_classes=10)

x1 = torch.randn(8, 128)
x2 = torch.randn(8, 128)

out = model(x1, x2)

exp.log("output_shape", list(out.shape))
exp.save_results()