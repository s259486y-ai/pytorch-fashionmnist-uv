import torch
import sys
from pathlib import Path

# プロジェクトのルートをパスに追加
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))

from src.model import FashionMNISTNet



def test_model_output_shape() -> None:
    model = FashionMNISTNet()
    x = torch.randn(4, 1, 28, 28)
    y = model(x)
    assert y.shape == (4, 10)
