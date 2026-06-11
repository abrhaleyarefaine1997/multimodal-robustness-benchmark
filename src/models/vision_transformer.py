import torch
import torch.nn as nn


class SimpleViT(nn.Module):
    def __init__(self, num_classes=10, dim=128, num_heads=4, depth=4):
        super().__init__()

        self.patch_embed = nn.Conv2d(3, dim, kernel_size=8, stride=8)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=num_heads,
            dim_feedforward=dim * 4,
            batch_first=False
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        self.norm = nn.LayerNorm(dim)

        self.head = nn.Sequential(
            nn.Linear(dim, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        x = self.patch_embed(x)
        x = x.flatten(2).permute(2, 0, 1)
        x = self.transformer(x)
        x = x.mean(dim=0)
        x = self.norm(x)
        return self.head(x)