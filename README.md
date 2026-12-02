# Is the model looking at the lungs?

**Detecting, locating and fixing a hidden shortcut in a chest X-ray classifier with explainable AI.**

[![tests](https://github.com/xabieralbizu2/V1_XRay_xAI/actions/workflows/tests.yml/badge.svg)](https://github.com/xabieralbizu2/V1_XRay_xAI/actions/workflows/tests.yml)
· [Report (PDF)](docs/report.pdf) · [Weights](https://huggingface.co/xabieralbizu2/xray-view-shortcut) · Author: Xabier Albizu Arias

![Demo: E1 vs debiased E4 on selected test X-rays](docs/demo.gif)
*Selected test cases. Left: E1. Right: E4. The heatmap is the exact class activation map. On a healthy portable AP film, E1 raises a false alarm from the black border next to the "PORTABLE" marker; E4 does not.*

## The story in 30 seconds

A pneumonia detector fine-tuned on RSNA looks good: **test AUC 0.865**. But chest X-rays come in two views. **AP** films are taken in bed on sicker patients, **PA** films standing on patients who can walk. In this data, pneumonia is 4× more common in AP. The model learned to use that.

- **Diagnosis.** Among *healthy* patients only, the model flags **18.4 % of AP films vs 2.8 % of PA films**. The usual check (AUC within each view) is blind to this, so a standard evaluation would have approved the model.
- **The explanations needed checking too.** Integrated Gradients gave the most convincing heatmaps and **failed the sanity check**. The two methods that passed disagreed about where the evidence lies. The exact, faithful-by-construction class activation map sided with the less plausible one.
- **The obvious fix makes things worse.** Cropping the image to the lungs *increases* the bias: the view can be read from the whole image, not just from text markers or cables.
- **What works.** A label-conditional adversary cuts the healthy false-alarm gap from **15.6 to 6.0 percentage points**, keeps within-view AUC within 0.01, and its explanations still point at the lesions.

## How the evidence was gathered

**1. Check the explanations first.** Randomise the model layer by layer: a faithful map should fall apart. The CAM methods do. Integrated Gradients keeps the anatomy, so it behaves partly like an edge detector, and it was dropped.

**2. The valid maps disagree.** Mean maps over healthy studies: one method says outside the lungs, the other inside. The exact class activation map at the last layer, faithful by construction, sides with "outside".

**3. So intervene on the image.** Blurring everything outside the lungs (no text, no cables) leaves the bias unchanged. Blurring the lungs leaves it too. The view is written all over the image in coarse features (framing, borders, body outline), which is why cropping to the lungs cannot fix it.

## Results (test set, single pass)

| Model | AUC AP | AUC PA | Healthy false-alarm gap AP − PA | Healthy flagged (of 1,302) | Opacities missed (of 902) |
|---|---|---|---|---|---|
| E1, fine-tuned | 0.817 | 0.824 | +15.6 pp | 75 | 85 |
| E2, lungs-only input | 0.807 | 0.805 | +24.1 pp | — | — |
| **E4, conditional adversary** | **0.818** | **0.817** | **+6.0 pp** [1.7, 10.4] | 98 | 107 |
| E1 + one threshold per view | 0.817 | 0.824 | −6.0 pp | 178 | 103 |

No fix wins on everything. E4 gives far fewer false alarms and needs no view at inference. A per-view threshold equalises sensitivity between views. Both miss about 20 more opacities than E1, because part of E1's sensitivity came from the shortcut itself. Overall AUC drops slightly (0.865 → 0.851): that part of the score was the shortcut.

## What I'd want a reviewer to notice

- **Pre-registered rules.** Metrics, hypotheses and the success rule were written down before the fixes were trained. All selection was done on validation. The fixes saw the test set once.
- **Explanations were validated before being used.** Cascading parameter randomisation (Adebayo et al., 2018), a same-layer control and an exact CAM reference.
- **Interventions over heatmaps.** For a global bias like this one, editing the input and retraining told more than any saliency map.
- **Uncertainty everywhere.** 3 seeds, bootstrap CIs, paired differences against the reference model.
- **Negative results reported.** IG failed the sanity check, and the lung-cropping fix failed.

## Limitations

Single dataset, no external validation. Part of the residual gap may be label noise in healthy AP studies, which cannot be tested without new radiologist reads. The test set was used to diagnose E1 before the bias metrics were fixed, so E1's reference gap is not a blind estimate. Only the comparison between fixes is.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
pytest   # synthetic data + published CSVs, no GPU or RSNA data needed
```

Data: see [`data/README.md`](data/README.md) (RSNA Pneumonia, Kaggle; not redistributed). Training ran on a Kaggle T4 (`notebooks/03_finetune.ipynb`, `notebooks/05_kaggle_train_fixes.ipynb`). Evaluation and explanations run locally (`notebooks/04*`, `notebooks/06_final_evaluation.ipynb`). Trained weights: [huggingface.co/xabieralbizu2/xray-view-shortcut](https://huggingface.co/xabieralbizu2/xray-view-shortcut).

```python
from huggingface_hub import hf_hub_download
from src.train import load_trained
path = hf_hub_download("xabieralbizu2/xray-view-shortcut", "e4_lam0.3_seed0.pt")
model = load_trained(path, device)
```

**Demo (local).** Compare E1 and E4 on your own X-ray, with the exact class activation map (downloads the weights from Hugging Face):

```bash
pip install gradio
python demo/app.py   # then open http://127.0.0.1:7860
```

```text
demo/       Gradio app: E1 vs E4 with exact CAM
src/        data, splits, models, training (E1/E2/E4), adversary, XAI methods, metrics
notebooks/  one notebook per stage, 01 → 06
results/    aggregated metrics behind every number above
tests/      metric properties, split disjointness, gradient reversal, published verdict
docs/       report, project log, figures
```

## References

Adebayo et al. (2018) Sanity checks for saliency maps · Cohen et al. (2022) TorchXRayVision · DeGrave et al. (2021) Shortcuts in COVID-19 detection · Draelos & Carin (2020) HiResCAM · Janizek et al. (2020) Adversarial approach for pneumonia classification · Selvaraju et al. (2017) Grad-CAM · Zech et al. (2018) Variable generalization of pneumonia models · Zhang et al. (2018) Adversarial bias mitigation.

## License

Code: MIT. Data: subject to the RSNA Pneumonia Detection Challenge rules.
