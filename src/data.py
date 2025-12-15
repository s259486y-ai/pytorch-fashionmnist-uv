from typing import Tuple
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloaders(
    data_dir: str = "./data",
    batch_size: int = 4,
) -> Tuple[DataLoader, DataLoader, Tuple[str, ...]]:
    """FashionMNISTの学習用・テスト用DataLoaderとクラス名タプルを返す。"""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,)),
        ]
    )

    trainset = datasets.FashionMNIST(
        root=data_dir,
        download=True,
        train=True,
        transform=transform,
    )
    testset = datasets.FashionMNIST(
        root=data_dir,
        download=True,
        train=False,
        transform=transform,
    )

    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False)

    classes: Tuple[str, ...] = (
        "T-shirt/top",
        "Trouser",
        "Pullover",
        "Dress",
        "Coat",
        "Sandal",
        "Shirt",
        "Sneaker",
        "Bag",
        "Ankle Boot",
    )
    return trainloader, testloader, classes
