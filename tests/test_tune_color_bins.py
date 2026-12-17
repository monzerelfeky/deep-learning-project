from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader

from src.data.color_bins import LABColorBins
from src.data.color_space import normalized_lab_to_rgb
from src.evaluation.tune_color_bins import FILES, checkpoints, rank, sweep


def test_unique_epochs(tmp_path):
    for name, epoch in zip(FILES, [14, 14, 21]):
        torch.save({"epoch": epoch, "mlflow_run_id": "a"}, tmp_path / name)
    assert [s["epoch"] for _, s in checkpoints(tmp_path)] == [14, 21]


def test_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        list(checkpoints(tmp_path))


def test_selection():
    a = dict(delta_e=13., chroma_mae=11., chroma_ratio_error=.2, psnr=24.)
    b = dict(a, delta_e=14., psnr=25.)
    assert min([a, b], key=rank) == a
    assert rank(dict(a, chroma_mae=10.)) < rank(a)


def test_single_forward_per_batch():
    torch.manual_seed(42)
    model = Mock()
    model.color_bins = LABColorBins()
    logits = torch.randn(3, 313, 4, 4)
    model.side_effect = [logits[:2], logits[2:]]
    light = torch.full((3, 1, 16, 16), .5)
    ab = model.color_bins.decode(logits, temperature=.38, output_size=(16, 16))
    target = normalized_lab_to_rgb(light, ab)
    expected = target[2].mean().item()/3
    target[2] = 0.
    data = [{"encoder_input": rgb, "l": l, "rgb": rgb} for rgb, l in zip(target, light)]
    rows, pics = sweep(model, DataLoader(data, batch_size=2), "cpu", [.38, 1.], [0, 2])
    assert model.call_count == 2
    assert pics.shape == (2, 4, 3, 16, 16)
    assert rows[0]["samples"] == 3
    assert rows[0]["mae"] == pytest.approx(expected, abs=1e-6)
    assert not torch.allclose(pics[:, 1], pics[:, 2])


