import random
import torch


class ModalityDropout:
    def __init__(self, drop_prob=0.3):
        self.drop_prob = drop_prob

    def __call__(self, modalities):
        """
        modalities = {
            "img": tensor,
            "graph": tensor (optional),
            ...
        }
        """

        if not isinstance(modalities, dict):
            return modalities

        out = {}
        for k, v in modalities.items():

            if v is None:
                out[k] = None
                continue

            if random.random() < self.drop_prob:
                # replace with zero tensor instead of None
                out[k] = torch.zeros_like(v)
            else:
                out[k] = v

        return out