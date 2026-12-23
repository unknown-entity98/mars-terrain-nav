"""Model shape tests with random weights (no download, no dataset)."""
import pytest

torch = pytest.importorskip("torch")
from src.model import MODELS, NUM_CLASSES, build_model, count_parameters, forward  # noqa: E402


@pytest.mark.parametrize("name", list(MODELS))
def test_forward_shape(name):
    model = build_model(name, pretrained=False).eval()
    with torch.no_grad():
        out = forward(model, torch.rand(1, 1, 64, 64))
    assert out.shape == (1, NUM_CLASSES, 64, 64)
    assert model.aux_classifier is None


def test_mobilenet_is_smaller():
    big = count_parameters(build_model("fcn_resnet50", pretrained=False))
    small = count_parameters(build_model("deeplabv3_mobilenet", pretrained=False))
    assert small < big / 2


def test_normalize_changes_output():
    model = build_model("fcn_resnet50", pretrained=False).eval()
    x = torch.rand(1, 1, 64, 64)
    with torch.no_grad():
        assert not torch.allclose(forward(model, x, normalize=True), forward(model, x, normalize=False))
