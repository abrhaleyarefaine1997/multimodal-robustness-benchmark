import torch
from torchvision import datasets
from torch.utils.data import DataLoader, random_split
from src.data.transforms import EuroSATTransforms
from src.robustness.sensor_degradation import SensorDegradation
from src.robustness.modality_dropout import ModalityDropout


def single_collate_fn(batch):
    images, labels = zip(*batch)
    images = torch.stack(images)
    labels = torch.tensor(labels)
    return images, labels


def multimodal_collate_fn(batch):
    images, labels = zip(*batch)
    images = torch.stack(images)
    labels = torch.tensor(labels)
    return images, images.clone(), labels


class NoisyDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, noise_prob=1.0):
        self.dataset = dataset
        self.noise = SensorDegradation()
        self.noise_prob = noise_prob

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        x, y = self.dataset[idx]
        if torch.rand(1).item() < self.noise_prob:
            x = self.noise(x)
        return x, y


def get_loaders(
    data_dir,
    batch_size=32,
    img_size=64,
    num_workers=2,
    seed=42,
    mode="single_modal",
    robustness=False,
    modality_dropout=False
):

    transform = EuroSATTransforms(img_size=img_size).clean

    dataset = datasets.ImageFolder(
        root=data_dir,
        transform=transform
    )

    train_size = int(0.8 * len(dataset))
    val_size = len(dataset) - train_size

    generator = torch.Generator().manual_seed(seed)

    train_set, val_set = random_split(
        dataset,
        [train_size, val_size],
        generator=generator
    )

    collate_fn = multimodal_collate_fn if mode == "multimodal" else single_collate_fn

    def apply_dropout(batch):
        x1, x2, y = multimodal_collate_fn(batch)
        data = {"x1": x1, "x2": x2}
        data = ModalityDropout()(data)
        return data["x1"], data["x2"], y

    train_collate = collate_fn

    if modality_dropout and mode == "multimodal":
        train_collate = apply_dropout

    train_loader_clean = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=train_collate
    )

    train_loader_noisy = None

    if robustness:
        noisy_train_set = NoisyDataset(train_set, noise_prob=1.0)

        train_loader_noisy = DataLoader(
            noisy_train_set,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            collate_fn=train_collate
        )

    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=collate_fn
    )

    return train_loader_clean, train_loader_noisy, val_loader, dataset.classes