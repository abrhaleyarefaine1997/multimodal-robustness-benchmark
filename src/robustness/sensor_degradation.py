import torch
import torchvision.transforms.functional as TF


class SensorDegradation:
    def __init__(
        self,
        noise_std=0.05,
        blur_prob=0.3,
        drop_prob=0.2,
        brightness_prob=0.3
    ):
        self.noise_std = noise_std
        self.blur_prob = blur_prob
        self.drop_prob = drop_prob
        self.brightness_prob = brightness_prob

    def add_noise(self, x):
        if torch.rand(1).item() < 0.5:
            noise = torch.randn_like(x) * self.noise_std
            x = x + noise
        return x

    def channel_dropout(self, x):
        if torch.rand(1).item() < self.drop_prob:
            if x.dim() == 3:
                c = torch.randint(0, x.shape[0], (1,)).item()
                x = x.clone()
                x[c] = 0
        return x

    def gaussian_blur(self, x):
        if torch.rand(1).item() < self.blur_prob:
            x = TF.gaussian_blur(x, kernel_size=3)
        return x

    def brightness_shift(self, x):
        if torch.rand(1).item() < self.brightness_prob:
            factor = 0.8 + 0.4 * torch.rand(1).item()
            x = x * factor
            x = torch.clamp(x, 0.0, 1.0)
        return x

    def __call__(self, x):
        x = self.add_noise(x)
        x = self.channel_dropout(x)
        x = self.gaussian_blur(x)
        x = self.brightness_shift(x)
        return x