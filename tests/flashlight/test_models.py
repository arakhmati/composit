import numpy as np
import torch
from torch import nn

import composit as cnp
import flashlight
from composit.types import LazyTensor


def assert_matches_torch(model, inputs):
    model.eval()
    with torch.no_grad():
        expected = model(inputs).numpy()

    output = flashlight.trace(model, inputs)
    assert isinstance(output, LazyTensor)
    np.testing.assert_allclose(cnp.evaluate(output), expected, rtol=1e-5, atol=1e-6, strict=True)


def test_transformer_encoder_layer():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = nn.TransformerEncoderLayer(
            d_model=8, nhead=2, dim_feedforward=16, dropout=0.0, activation="gelu", batch_first=True
        )
        assert_matches_torch(model, torch.randn(2, 5, 8))


class ResidualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 3, kernel_size=3, padding=1, bias=False)
        self.norm = nn.BatchNorm2d(3, eps=1e-3)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        output = self.norm(self.conv(x))
        output += x
        return self.relu(output)


def test_residual_block_with_running_statistics():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = ResidualBlock()
        model.norm.running_mean.copy_(torch.tensor([-0.5, 0.25, 1.0]))
        model.norm.running_var.copy_(torch.tensor([0.25, 2.0, 0.5]))
        assert_matches_torch(model, torch.randn(2, 3, 5, 7))


def test_convolution_and_pooling():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        model = nn.Sequential(
            nn.Conv2d(3, 4, 3, padding=1),
            nn.GroupNorm(2, 4),
            nn.SiLU(),
            nn.MaxPool2d(2),
            nn.AvgPool2d(2),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(4, 2),
        )
        assert_matches_torch(model, torch.randn(2, 3, 8, 12))
