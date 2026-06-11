import torch
import torch.nn as nn


class GatedFusion(nn.Module):
    def __init__(self, img_size=64, num_classes=10, hidden_dim=256):
        super().__init__()

        in_dim = 3 * img_size * img_size

        # shared encoder
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU()
        )

        # gate works on concatenated features
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim * 2),
            nn.Sigmoid()
        )

        # classifier
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, num_classes)
        )

    def forward(self, x1, x2):
        x1 = self.encoder(x1)
        x2 = self.encoder(x2)

        x = torch.cat([x1, x2], dim=1)  # [B, 2*hidden]

        g = self.gate(x)                # same shape
        x = x * g                       # element-wise

        return self.classifier(x)