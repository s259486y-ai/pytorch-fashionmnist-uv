import torch
from torch import nn, optim

from src.data import get_dataloaders
from src.model import FashionMNISTNet
from src.train import train_one_epoch, evaluate


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    trainloader, testloader, _ = get_dataloaders(batch_size=64)
    model = FashionMNISTNet().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

    for epoch in range(3):
        loss = train_one_epoch(model, trainloader, criterion, optimizer, device)
        acc = evaluate(model, testloader, device)
        print(f"Epoch {epoch + 1}: loss={loss:.4f}, acc={acc:.4f}")


if __name__ == "__main__":
    main()
