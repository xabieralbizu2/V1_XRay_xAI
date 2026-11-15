"""Tests for the PyTorch components: gradient reversal (E4), head initialisation, XAI metrics.

Skipped automatically if torch is not installed. No pretrained weights are downloaded.
"""
import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
nn = torch.nn

from src.adversarial import ViewAdversary, _GradReverse  # noqa: E402
from src.xai_metrics import box_masks, lung_attribution_fraction  # noqa: E402


# --- gradient reversal (E4) -------------------------------------------------------------------

@pytest.mark.parametrize("weight", [0.0, 0.3, 3.0])
def test_grad_reverse_is_identity_forward_and_flips_gradient(weight):
    x = torch.randn(8, 1, requires_grad=True)
    y = _GradReverse.apply(x, weight)
    assert torch.equal(y, x)
    y.sum().backward()
    assert torch.allclose(x.grad, torch.full_like(x, -weight))


def test_adversary_pushes_classifier_against_its_own_loss():
    """The classifier gets minus lambda times the gradient it would get if it helped the adversary."""
    torch.manual_seed(0)
    adv = ViewAdversary()
    logit = torch.randn(32, 1, requires_grad=True)
    label = torch.randint(0, 2, (32, 1)).float()
    view = torch.randint(0, 2, (32, 1)).float()
    loss = nn.functional.binary_cross_entropy_with_logits

    loss(adv(logit, label, weight=1.0), view).backward()
    g_reversed = logit.grad.clone()
    logit.grad = None
    loss(adv.net(torch.cat([logit, label], dim=1)), view).backward()
    assert torch.allclose(g_reversed, -logit.grad)
    assert adv(logit, label, weight=0.3).shape == (32, 1)


# --- head initialisation: before training, E1 == E0 ---------------------------------------------

class _FakeXRV(nn.Module):
    """Stand-in for a TorchXRayVision DenseNet: features, classifier and pathology names."""

    def __init__(self):
        super().__init__()
        self.features = nn.Conv2d(1, 16, 3, padding=1)
        self.classifier = nn.Linear(16, 3)
        self.pathologies = ["Atelectasis", "Lung Opacity", "Pneumonia"]


def test_opacity_head_reproduces_pretrained_output():
    pytest.importorskip("torchxrayvision")
    from src.models import OpacityNet

    torch.manual_seed(0)
    base = _FakeXRV()
    model = OpacityNet(base, init_from="Lung Opacity")
    x = torch.randn(4, 1, 32, 32)
    with torch.no_grad():
        emb = model.embed(x)
        expected = base.classifier(emb)[:, 1:2]
        assert torch.allclose(model(x), expected, atol=1e-6)


# --- XAI metrics ------------------------------------------------------------------------------

def test_uniform_map_has_laf_equal_to_lung_area_and_ratio_one():
    masks = np.zeros((2, 10, 10), dtype=bool)
    masks[:, :, :3] = True  # lungs cover 30 % of the image
    maps = np.ones((2, 10, 10))
    laf, ratio = lung_attribution_fraction(maps, masks)
    assert np.allclose(laf, 0.3)
    assert np.allclose(ratio, 1.0)


def test_laf_ignores_negative_attribution_and_flags_empty_maps():
    masks = np.zeros((2, 10, 10), dtype=bool)
    masks[:, :5] = True
    maps = np.full((2, 10, 10), -1.0)
    maps[0, :5] = 2.0  # all positive attribution inside the lungs
    laf, ratio = lung_attribution_fraction(maps, masks)
    assert laf[0] == pytest.approx(1.0) and ratio[0] == pytest.approx(2.0)
    assert np.isnan(laf[1])  # no positive attribution at all


def test_box_masks_rasterise_boxes_at_224():
    boxes = pd.DataFrame({"patientId": ["a", "b"], "x": [0, np.nan], "y": [512, np.nan],
                          "width": [512, np.nan], "height": [512, np.nan]})
    out = box_masks(boxes, ["a", "b", "c"], tol_px=0)
    assert out.shape == (3, 224, 224)
    # bottom-left quarter (x 0-512, y 512-1024 at 1024 px), end pixel included in x
    assert out[0, 112:224, 0:113].all() and out[0].sum() == 112 * 113
    assert not out[1].any() and not out[2].any()  # NaN box and unknown patient
