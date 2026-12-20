"""Model smoke tests: builds the network and checks shapes. No dataset needed.

The first run downloads torchvision's pretrained weights (about 135 MB).
"""
import pytest

torch = pytest.importorskip("torch")
from src.model import NUM_CLASSES, build_model, forward  # noqa: E402


@pytest.fixture(scope="module")
def model():
    try:
        return build_model().eval()
    except Exception as exc:  # no network: skip rather than fail
        pytest.skip(f"couldn't load pretrained weights: {exc}")


def test_forward_shape(model):
    with torch.no_grad():
        out = forward(model, torch.rand(2, 1, 64, 64))
    assert out.shape == (2, NUM_CLASSES, 64, 64)


def test_normalize_changes_input(model):
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        a = forward(model, x, normalize=True)
        b = forward(model, x, normalize=False)
    assert not torch.allclose(a, b)
