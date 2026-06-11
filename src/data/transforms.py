import sys
import os
sys.path.append("/Users/a1234/Documents/myProject/robust-multimodal-representation-learning")
import torchvision.transforms as T


class EuroSATTransforms:

    def __init__(self, img_size=64):

        self.normalize = T.Normalize(
            mean=[0.5, 0.5, 0.5],
            std=[0.5, 0.5, 0.5]
        )

        self.clean = T.Compose([
            T.Resize((img_size, img_size)),
            T.ToTensor(),
            self.normalize
        ])

        self.train = T.Compose([
            T.Resize((img_size, img_size)),
            T.RandomHorizontalFlip(),
            T.RandomRotation(20),
            T.ToTensor(),
            self.normalize
        ])