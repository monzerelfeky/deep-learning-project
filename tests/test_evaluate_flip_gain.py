import torch
from torch import nn

from src.evaluation.evaluate_flip_gain import predict_ab


class DummyModel(nn.Module):

    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return x[:, :2]


class AsymmetricModel(nn.Module):

    def forward(self, x):
        return x[:, :2] + torch.arange(
            x.shape[-1],
            device=x.device,
            dtype=x.dtype
        ).view(1, 1, 1, -1)


def test_output_shape():

    model = DummyModel()
    x = torch.randn(2, 3, 64, 64)

    output = predict_ab(model, x)

    assert output.shape == (2, 2, 64, 64)


def test_without_flip():

    model = DummyModel()
    x = torch.randn(2, 3, 32, 32)

    output = predict_ab(model, x, flip=False)

    assert torch.allclose(output, x[:, :2])
    assert model.calls == 1


def test_flip_consistency():

    model = DummyModel()
    x = torch.randn(2, 3, 32, 32)

    output = predict_ab(model, x, flip=True)

    assert torch.allclose(output, x[:, :2])
    assert model.calls == 2


def test_chroma_gain():

    model = DummyModel()
    x = torch.randn(2, 3, 32, 32)

    output = predict_ab(
        model, x, flip=True, gain=1.25
    )

    expected = x[:, :2] * 1.25

    assert torch.allclose(output, expected)


def test_flip_averaging():

    model = AsymmetricModel()
    x = torch.zeros(1, 3, 8, 8)

    output = predict_ab(model, x, flip=True)

    expected = torch.full_like(output, 3.5)

    assert torch.allclose(output, expected)


def test_zero_gain():

    model = DummyModel()
    x = torch.randn(1, 3, 32, 32)

    output = predict_ab(model, x, gain=0.0)

    assert torch.allclose(
        output,
        torch.zeros_like(output)
    )


def test_no_gradients():

    model = DummyModel()

    x = torch.randn(
        1, 3, 32, 32,
        requires_grad=True
    )

    output = predict_ab(model, x)

    assert not output.requires_grad