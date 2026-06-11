import torch
from src.models.graph_encoder import GCNLayer
from experiments.experiment_manager import ExperimentRunner

exp = ExperimentRunner("gnn_test")

model = GCNLayer(in_dim=16, hidden_dim=32, num_classes=2)

x = torch.randn(10, 16)
adj = torch.eye(10)

out = model(x, adj)

exp.log("output_shape", list(out.shape))
exp.save_results()