# Is the model looking at the lungs? Detecting and fixing view bias in a chest X-ray classifier with XAI

**Author:** Xabier Albizu Arias
**Status:** ✅ Stages 1–6 complete. Report in progress.

## TL;DR

Deep learning models for chest X-rays can be right for the wrong reasons. Instead of the lung opacity, they may rely on *shortcuts* such as the acquisition view: AP films are taken in bed on sicker patients, PA films standing on patients who can walk.

This project fine-tunes a **pretrained DenseNet-121** (TorchXRayVision, CheXpert) for lung-opacity detection on **RSNA Pneumonia** and uses explainability to diagnose, locate and fix that shortcut.

1. **Diagnosis.** The fine-tuned model (E1) is a good classifier (test AUC 0.865, 0.82 within each view) but depends on the view: at a screening threshold, **18.4 % of healthy AP vs 2.8 % of healthy PA** studies are flagged. Fine-tuning created most of it (view leakage 0.63 → 0.79). Within-view AUC, the usual check, cannot see this bias.
2. **Location.** Saliency maps were sanity-checked first (Integrated Gradients failed). The two valid methods disagree on where the evidence is, so the question was settled by intervening on the image: text, cables and borders are not the cause. The bias lives in the lung region itself.
3. **Fix.** Training on lung-only images (E2) makes things worse. A conditional view adversary (E4) cuts the healthy false-alarm gap from **15.6 to 6.0 percentage points** with no loss of within-view AUC, and its explanations still point at the lesions. A per-view threshold, the trivial baseline, also works but trades the errors differently.

![Final results on the test set](docs/figures/stage6_bias_summary.png)

The full protocol, decisions and limitations are in [`docs/PROYECTO.md`](docs/PROYECTO.md).

## Repository structure

```text
xai-cxr-shortcuts/
├── README.md              # this file, updated stage by stage
├── pyproject.toml         # makes src/ installable (pip install -e .)
├── requirements.txt
├── data/README.md         # how to obtain the data (not redistributed)
├── docs/
│   ├── PROYECTO.md        # question, models, frozen metrics, findings, limitations
│   └── figures/           # figures used in this README
├── notebooks/             # one notebook per stage, imports from src/
│   ├── 01_eda.ipynb
│   ├── 02_baselines.ipynb
│   ├── 03_finetune.ipynb
│   ├── 04_explain.ipynb               # 4a: lung masks and sanity checks
│   ├── 04b_bias_localisation.ipynb    # 4b: masking tests, attributions, probe
│   ├── 05_kaggle_train_fixes.ipynb    # 5: training E2 and E4 on Kaggle
│   └── 06_final_evaluation.ipynb      # 6: single pass over the test set
├── results/               # aggregated metrics only (no per-patient data)
├── splits/
│   └── patient_splits.csv # patientId + split (no labels)
└── src/
    ├── data.py            # labels, DICOM metadata, data root discovery
    ├── splits.py          # patient-level stratified splits
    ├── preprocess.py      # DICOM -> 224 px uint8 memory-mapped cache
    ├── dataset.py         # PyTorch dataset over the cache
    ├── models.py          # TorchXRayVision DenseNet + single-logit head
    ├── train.py           # fine-tuning (E1, E2 lung-only input, E4 adversary)
    ├── adversarial.py     # gradient reversal + view adversary
    ├── masks.py           # lung segmentation, hulls, masked datasets
    ├── explain.py         # Grad-CAM, HiResCAM, Integrated Gradients
    ├── sanity.py          # cascading parameter randomisation
    ├── xai_metrics.py     # lung attribution fraction, pointing game
    ├── probe.py           # linear probe for the view
    ├── evaluate.py        # operating points, M1–M3, paired bootstrap
    ├── metrics.py         # bootstrap AUC, AUC by subgroup
    ├── viz.py             # overlays and the final figure
    └── utils.py           # device selection (CUDA / MPS / CPU)
```

Not versioned: DICOMs, image cache, masks, labels, predictions and checkpoints (`data/`, `checkpoints/`).

## Setup

**Local (evaluation and explanations).**

```bash
python -m venv .venv-xai && source .venv-xai/bin/activate
pip install -r requirements.txt
pip install -e .
```

Then follow [`data/README.md`](data/README.md) to download the RSNA data.

**Kaggle (training).** Attach the RSNA competition as input and enable a GPU (T4):

```python
!git clone -q https://github.com/xabieralbizu2/V1_XRay_xAI /kaggle/working/xai-cxr-shortcuts
!pip install -q torchxrayvision pydicom
import sys; sys.path.insert(0, "/kaggle/working/xai-cxr-shortcuts")
```

E1 training cells are at the top of `notebooks/03_finetune.ipynb`; E2 and E4 in `notebooks/05_kaggle_train_fixes.ipynb`.

## Data

[RSNA Pneumonia Detection Challenge](https://www.kaggle.com/c/rsna-pneumonia-detection-challenge) (Kaggle, 2018): frontal chest X-rays from the NIH ChestX-ray14 dataset, annotated by radiologists with bounding boxes of pneumonia-related lung opacities. DICOM headers provide view position, sex and age.

## Progress log

### Stage 1 — Exploratory analysis by subgroup ✅

**Goal.** Before training anything, check whether the dataset contains a spurious correlation the model could exploit.

**How.** `src/data.py` builds one row per patient from the labels file and the DICOM headers (no pixel data). Notebook: `notebooks/01_eda.ipynb`.

**Results.** 26,684 patients, overall prevalence of lung opacity 22.5%.

| Subgroup | Patients | Prevalence |
|---|---:|---:|