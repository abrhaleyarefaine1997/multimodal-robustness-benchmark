import torch
from src.robustness.modality_dropout import ModalityDropout
from experiments.experiment_manager import ExperimentRunner

exp = ExperimentRunner("modality_dropout_test")

dropper = ModalityDropout(drop_prob=0.4)

sample = {
    "image": torch.randn(3, 64, 64),
    "ecg": torch.randn(1, 256)
}

out = dropper(sample)

exp.log("input_keys", list(sample.keys()))
exp.log("output_keys", list(out.keys()))
exp.save_results()