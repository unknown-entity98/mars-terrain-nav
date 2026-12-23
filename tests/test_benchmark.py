"""Benchmark helpers that need no dataset or checkpoint."""
import importlib.util
from pathlib import Path

import torch

spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).parent.parent / "scripts" / "benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_prepare_shape_and_normalisation():
    img = torch.full((1, 1, 700, 600), 0.5)
    x = benchmark.prepare(img, 256, normalize=True)
    assert x.shape == (1, 3, 256, 256) and x.dtype.name == "float32"
    assert abs(x[0, 0].mean() - (0.5 - 0.485) / 0.229) < 1e-4
    raw = benchmark.prepare(img, 128, normalize=False)
    assert raw.shape == (1, 3, 128, 128) and abs(raw.mean() - 0.5) < 1e-6
