"""Gradio demo: does the model look at the lungs? E1 (shortcut) vs E4 (debiased).

Upload a frontal chest X-ray (PNG, JPG or DICOM). The app shows the opacity probability of
E1 (standard fine-tuning) and E4 (label-conditional view adversary), each the mean logit of
3 seeds, with its exact class activation map: the last-layer map that sums to the logit
minus the bias, so it is faithful to the score by construction.

Research and educational use only. Not a medical device.
"""
import matplotlib
import numpy as np
import pydicom
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchxrayvision as xrv
from huggingface_hub import hf_hub_download
from PIL import Image
from skimage.transform import resize

import gradio as gr

REPO = "xabieralbizu2/xray-view-shortcut"
RUNS = {
    "E1": [f"e1_seed{s}.pt" for s in range(3)],
    "E4": [f"e4_lam0.3_seed{s}.pt" for s in range(3)],
}
SIZE = 224
DEVICE = torch.device("cpu")


class OpacityNet(nn.Module):
    """Same architecture as src/models.py: DenseNet-121 features + one-logit head."""

    def __init__(self):
        super().__init__()
        base = xrv.models.DenseNet(weights="densenet121-res224-chex")
        self.features = base.features
        self.classifier = nn.Linear(base.classifier.in_features, 1)

    def forward(self, x):
        a = F.relu(self.features(x))
        return self.classifier(F.adaptive_avg_pool2d(a, 1).flatten(1))

    @torch.no_grad()
    def logit_and_cam(self, x):
        """Logit and exact CAM (7x7): sum over the map = logit - bias."""
        a = F.relu(self.features(x))                               # (1, 1024, 7, 7)
        w = self.classifier.weight[0][None, :, None, None]
        cam = (w * a).sum(1) / (a.shape[-2] * a.shape[-1])         # (1, 7, 7)
        logit = cam.sum(dim=(1, 2)) + self.classifier.bias
        return logit.item(), cam[0]


def load_models():
    models = {}
    for name, files in RUNS.items():
        models[name] = []
        for f in files:
            m = OpacityNet()
            m.load_state_dict(torch.load(hf_hub_download(REPO, f), map_location="cpu"))
            models[name].append(m.eval().to(DEVICE))
    return models


MODELS = load_models()


def read_image(path: str) -> np.ndarray:
    """Grey-scale image as float in [0, 255], bone bright (same as src/preprocess.py)."""
    if path.lower().endswith(".dcm"):
        ds = pydicom.dcmread(path)
        img = ds.pixel_array.astype(np.float32)
        img = img / (2 ** int(ds.BitsStored) - 1) * 255.0
        if ds.PhotometricInterpretation == "MONOCHROME1":
            img = 255.0 - img
        return img
    return np.asarray(Image.open(path).convert("L"), dtype=np.float32)


def preprocess(img: np.ndarray) -> tuple[np.ndarray, torch.Tensor]:
    """224x224, then scaled to the TorchXRayVision range [-1024, 1024]."""
    small = resize(img, (SIZE, SIZE), anti_aliasing=True, preserve_range=True)
    small = np.clip(small.round(), 0, 255)
    x = torch.from_numpy((small / 255.0 * 2.0 - 1.0) * 1024.0).float()[None, None]
    return small.astype(np.uint8), x.to(DEVICE)


def overlay(gray: np.ndarray, cam: torch.Tensor, vmax: float) -> np.ndarray:
    """Positive part of the CAM, upsampled and blended over the image."""
    heat = F.interpolate(cam.clamp(min=0)[None, None], size=(SIZE, SIZE), mode="bilinear",
                         align_corners=False)[0, 0].numpy()
    heat = np.clip(heat / (vmax + 1e-8), 0, 1)
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32) / 255.0
    colour = matplotlib.colormaps["jet"](heat)[..., :3]
    alpha = 0.45 * heat[..., None]
    out = (1 - alpha) * rgb + alpha * colour
    return (out * 255).astype(np.uint8)


def predict(path):
    if path is None:
        raise gr.Error("Upload a frontal chest X-ray first.")
    gray, x = preprocess(read_image(path))
    results = {}
    for name, seeds in MODELS.items():
        outs = [m.logit_and_cam(x) for m in seeds]
        logit = float(np.mean([o[0] for o in outs]))
        cam = torch.stack([o[1] for o in outs]).mean(0)    # CAM of the mean logit
        results[name] = (1 / (1 + np.exp(-logit)), cam)
    vmax = max(float(c.clamp(min=0).max()) for _, c in results.values())   # same colour scale
    p1, p4 = results["E1"][0], results["E4"][0]
    summary = (
        f"**E1 (standard):** {p1:.1%}  ·  **E4 (debiased):** {p4:.1%}  ·  "
        f"difference {100 * (p1 - p4):+.1f} points"
    )
    return (overlay(gray, results["E1"][1], vmax), overlay(gray, results["E4"][1], vmax), summary)


DESCRIPTION = """
### Does the model look at the lungs?

Chest X-rays come in two views. **AP** films are taken in bed on sicker patients and **PA** films
standing. A pneumonia detector fine-tuned on RSNA (**E1**) learned to use the view as a shortcut:
among healthy patients it flagged 18.4 % of AP films vs 2.8 % of PA films. **E4** was trained with
a view adversary and cuts that gap from 15.6 to 6.0 percentage points without losing
within-view performance.

Upload a **frontal chest X-ray** to compare both models. The heatmap is the *exact class
activation map*: the last-layer contributions that add up to the score, so it shows what
actually drives it, at a coarse 7×7 resolution.

[Code and report](https://github.com/xabieralbizu2/V1_XRay_xAI) ·
[Weights](https://huggingface.co/xabieralbizu2/xray-view-shortcut)

**Research and educational use only. Not a medical device. Do not upload identifiable patient data.**
"""

with gr.Blocks(title="Is the model looking at the lungs?") as demo:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        inp = gr.Image(type="filepath", label="Chest X-ray (PNG / JPG)", image_mode="L")
        dcm = gr.File(label="…or a DICOM file", file_types=[".dcm"])
    btn = gr.Button("Analyse", variant="primary")
    summary = gr.Markdown()
    with gr.Row():
        out1 = gr.Image(label="E1, standard fine-tuning: exact CAM")
        out4 = gr.Image(label="E4, debiased with a view adversary: exact CAM")
    btn.click(lambda img, f: predict(f if f is not None else img),
              inputs=[inp, dcm], outputs=[out1, out4, summary])

if __name__ == "__main__":
    demo.launch()
