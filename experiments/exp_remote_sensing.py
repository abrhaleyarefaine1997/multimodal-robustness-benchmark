from src.data.eurosat_dataset import get_eurosat_loaders
from src.models.vision_encoder import ResNetEncoder
from src.training.train_single_modal import train

data_dir = "data/eurosat/2750"

train_loader, val_loader, classes = get_eurosat_loaders(data_dir)

model = ResNetEncoder(num_classes=len(classes))

train(
    model,
    train_loader,
    val_loader,
    epochs=10,
    lr=1e-3,
    exp_name="remote_sensing_resnet"
)