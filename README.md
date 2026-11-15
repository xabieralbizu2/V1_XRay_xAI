# Is the model looking at the lungs? Detecting and fixing view bias in a chest X-ray classifier with XAI

[![tests](https://github.com/xabieralbizu2/V1_XRay_xAI/actions/workflows/tests.yml/badge.svg)](https://github.com/xabieralbizu2/V1_XRay_xAI/actions/workflows/tests.yml)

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
├── pyproject.toml         # package, pinned dependencies, pytest and ruff config
├── requirements.txt       # pinned versions of the evaluation environment
├── requirements-dev.txt   # pytest, ruff
├── .github/workflows/     # CI: lint and tests on every push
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
├── tests/                 # unit tests for metrics, splits, adversary and XAI metrics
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

**Tests.** They use synthetic data and the published CSVs, so no RSNA data or GPU is needed:

```bash
pip install -r requirements-dev.txt
pytest
```

They check that the primary metrics behave as claimed (for example, a constant "AP bonus" leaves
within-view AUC unchanged but raises view leakage and the Normal false-positive gap), that the
published verdict in `results/stage6_verdict.csv` follows from the published metrics, that the
patient splits are disjoint, and that the gradient reversal layer flips the gradient by −λ.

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
| AP view | 12,173 | **38.3%** |
| PA view | 14,511 | **9.3%** |
| Female | 11,518 | 21.7% |
| Male | 15,166 | 23.1% |
| Age < 40 | 9,044 | 25.5% |
| Age 40–65 | 14,167 | 20.7% |
| Age > 65 | 3,468 | 22.5% |

| View | Lung Opacity | No Lung Opacity / Not Normal | Normal |
|---|---:|---:|---:|
| AP | 38.3% | 48.2% | 13.4% |
| PA | 9.3% | 41.0% | 49.7% |

**Conclusions.**

- **The view is a strong potential shortcut.** AP images have 4.1× the prevalence of PA images. A rule that only looks at the view would reach an AUC of about 0.71 (computed analytically from the counts above) without seeing the lungs.
- AP images are rarely normal (13% vs. 50% in PA), because AP portable films are taken on sicker, bedridden patients. "Looking like an AP film" is therefore highly predictive of "not normal".
- Sex and age show small differences in prevalence. They are not strong shortcuts but will be used for the fairness analysis.
- 5 patients have invalid ages (0 or > 120) and are excluded.

**Decision.** The shortcut hypothesis is plausible, so the project continues with the main plan.

### Stage 2a — Splits, metadata-only baseline (B1) and image cache ✅

**Splits.** Patient-level 70/15/15 split stratified by target × view, after removing the 5 patients with invalid ages. All experiments use the same assignment (`splits/patient_splits.csv`).

| Split | Patients | Prevalence | AP share |
|---|---:|---:|---:|
| Train | 18,675 | 22.5% | 45.6% |
| Validation | 4,002 | 22.5% | 45.6% |
| Test | 4,002 | 22.5% | 45.6% |

**B1: logistic regression on view, sex and age only (no image).** Test ROC-AUC with 95% bootstrap CI:

| Subset | AUC |
|---|---|
| Overall | 0.727 [0.709, 0.746] |
| Within AP | 0.552 [0.524, 0.578] |
| Within PA | 0.545 [0.504, 0.588] |

**Conclusions.**

- Metadata alone reaches an AUC of 0.73 without looking at the image. Almost all of it comes from the view: within each view the AUC drops to ~0.55.
- This "high overall, near-chance within group" pattern is the signature of a pure shortcut model. *(Stage 3 shows that the overall-to-within-view drop is not enough to detect a partial shortcut in an image model; see "Lesson learned" below.)*
- Visual inspection shows that AP images carry visible cues (ECG leads, lines, tubes, text markers) even when the label is negative.

**Image cache.** The 26,679 DICOMs were resized once to 224×224 `uint8` (~1.3 GB, memory-mapped) in `data/processed/`.

### Stage 2b — Zero-shot pretrained model (E0) ✅

DenseNet-121 from TorchXRayVision trained **only on CheXpert** (`densenet121-res224-chex`), evaluated as is on the RSNA test split. It saw no NIH or RSNA images, so there is no test leakage. Test ROC-AUC with 95% bootstrap CI:

| Model | Overall | Within AP | Within PA |
|---|---|---|---|
| B1 (metadata only) | 0.727 [0.709, 0.746] | 0.552 [0.524, 0.578] | 0.545 [0.504, 0.588] |
| E0 `Lung Opacity` output | **0.779** [0.762, 0.794] | 0.695 [0.670, 0.719] | 0.747 [0.713, 0.778] |
| E0 `Pneumonia` output | 0.749 [0.732, 0.766] | 0.692 [0.667, 0.715] | 0.724 [0.687, 0.760] |

**Conclusions.**

- The pretrained model relies on image content. Its AUC stays at 0.70–0.75 within each view, while the metadata baseline collapses to ~0.55.
- AP images are harder (0.695 vs 0.747). AP negatives are rarely normal (13%), so separating pneumonia from other findings is harder than in PA.
- The `Lung Opacity` output matches the RSNA label best and is used as the E0 reference.

### Stage 3 — Fine-tuning (E1) and view-bias diagnosis ✅

**Training.** E0 was fine-tuned on the RSNA training split with a single "opacity" head initialised from its *Lung Opacity* unit. Settings: AdamW (backbone 1e-4, head 1e-3), warm-up + cosine schedule, augmentation without horizontal flip, early stopping on validation AUC, 3 seeds × 12 epochs on a Kaggle T4 (~104 s/epoch). Validation AUC rose from 0.791 (epoch 0 = E0) to 0.870, with all seeds agreeing to within 0.001.

![E1 validation AUC per epoch](docs/figures/e1_val_auc.png)

**Test AUC** (E1 = mean of 3 seeds):

| Model | Overall | AP only | PA only |
|---|---|---|---|
| B1 (metadata only) | 0.727 | 0.552 | 0.545 |
| E0 (pretrained) | 0.779 | 0.695 | 0.747 |
| E1 (fine-tuned) | **0.865** [0.852, 0.877] | **0.817** [0.798, 0.836] | **0.824** [0.797, 0.851] |

E1 is a much better classifier than E0, also within each view. But does it use the view?

**Naive stress test (confounded).** We split the test set into *aligned* (AP positives + PA negatives) and *inverted* (PA positives + AP negatives). The AUC falls from 0.96 to 0.52, which looks like a collapse. But the two sets also differ in difficulty: AP negatives are mostly *No Lung Opacity / Not Normal* (only 14 % Normal vs 48 % in PA), and PA lesions are half the size (median box area 58k vs 110k px²). With *Normal* negatives only, inverted AUC recovers to 0.81 for both E0 and E1.

**View leakage.** Among *Normal* studies only, how well does the score separate AP from PA? (0.5 = the score ignores the view.)

| Model | View leakage (AUC) |
|---|---|
| E0 | 0.627 [0.587, 0.666] |
| E1 | **0.785 [0.755, 0.814]** |

**Practical impact.** At a screening threshold set on validation (90 % sensitivity, probability 0.106):

| Class | View | n | Flagged as opacity |
|---|---|---:|---:|
| Normal | AP | 250 | **18.4 %** |
| Normal | PA | 1,052 | **2.8 %** |
| Lung Opacity | AP | 700 | 96.0 % |
| Lung Opacity | PA | 202 | 71.8 % |

A healthy AP patient is 6.6× more likely to get a false alarm than a healthy PA patient. (The sensitivity gap is partly confounded by lesion size, so the Normal rows are the clean comparison.)

**Lesson learned.** Within-view AUC only compares patients of the same view, so it cannot see a constant "AP bonus" added to every AP image. The bias only appears when patients from different views are compared. This is why view leakage and the Normal false-positive gap replace the overall-to-within-view drop as primary metrics (see `docs/PROYECTO.md`, section 5).

**Conclusion.** Fine-tuning on RSNA improved detection **and** amplified the dependence on view. A healthy AP film receives a higher opacity score than a healthy PA film. The bias can come from three sources:

- **H1:** cues outside the lungs (text, devices).
- **H2:** AP projection physics inside the lungs.
- **H3:** less reliable *Normal* labels in AP.

Stage 4 is designed to tell H1 and H2 apart.

### Stage 4a — Lung masks and sanity checks ✅

**Lung masks.** TorchXRayVision PSPNet (ChestX-Det), union of both lungs, 224 px. 98.1 % of masks have two lungs and a plausible area (median 0.30 of the image); about 37/40 random masks pass visual review. Failures are under-segmentation of dense consolidations and rotated or poorly exposed AP films. Suspect masks (1.9 %) are excluded from mask-based analyses. Lungs look smaller in AP (mean area 0.28 vs 0.32 in PA), so the lung silhouette itself carries some view information.

**Sanity check (cascading parameter randomisation, 200 validation images).** Spearman correlation between the original map and the map after randomising the model from the top down to each layer:

| Method | after classifier | after denseblock4 | after conv0 | Verdict |
|---|---|---|---|---|
| Grad-CAM | −0.20 | 0.09 | 0.14 | pass |
| HiResCAM (denseblock3) | 0.07 | −0.25 | 0.07 | pass |
| Integrated Gradients | 0.63 | 0.59 | 0.26 | **fail** |

Integrated Gradients keeps most of its structure after the head and last block are randomised, behaving partly as an edge detector (as reported by Adebayo et al., 2018). Only the CAM methods are used from here on.

### Stage 4b — Where does the bias come from? ✅

**Question.** Is the view read from cues **outside** the lungs (H1: text, cables, borders) or from the **lung region** itself (H2: projection physics, lung shape)? Validation set, suspect masks excluded, rules fixed before running.

![What the model sees in each masking condition](docs/figures/masking_conditions.png)

| Input (E1, mean of 3 seeds) | View leakage | AUC AP / PA |
|---|---|---|
| Full image | 0.794 [0.760, 0.826] | 0.806 / 0.851 |
| Lungs only, outside black | 0.699 [0.658, 0.738] | 0.669 / 0.762 |
| Lungs only, outside blurred | 0.790 [0.756, 0.824] | 0.803 / 0.845 |
| Outside only, lungs blurred | 0.780 [0.745, 0.815] | 0.759 / 0.797 |

- **The decisive test is inconclusive by its own rule.** With the outside set to black, leakage drops, but AUC drops by 0.14 (> 0.05): the input is too unusual for E1. E2, trained on lung-only images, decides (Stage 5).
- **Text, cables and borders are not the cause.** Blurring the outside removes them and leaves leakage unchanged (0.790).
- **The view is readable from coarse appearance in either region** (0.78 with the lungs blurred).
- **The two valid explanation methods disagree.** On Normal studies Grad-CAM puts attribution mostly outside the lungs (lung attribution ratio 0.41 / 0.38; 1 = no preference) and HiResCAM inside (1.57 / 1.34). Only HiResCAM finds the lesions (pointing game 0.72 in AP vs 0.46 by chance; Grad-CAM is below chance). Heatmaps alone cannot settle H1 vs H2.
- **The view is in the representation before fine-tuning** (linear probe AUC 0.997 for E0, 0.998 for E1). What changes is that the head uses it: the mean logit gap between Normal AP and Normal PA grows from 0.76 to 1.22.

![Mean attribution maps, Normal AP vs Normal PA](docs/figures/mean_attribution_normal_ap_pa.png)

### Stage 5 — Fixes (E2, E4) ✅

- **E2, lung-only input.** Convex hull of each lung, dilated 5 px, outside set to black; trained and evaluated that way.
- **E4, conditional view adversary.** A small network tries to predict the view from the logit and the true label; a gradient reversal layer trains the classifier to defeat it (Zhang et al., 2018; Janizek et al., 2020). λ sets its strength.
- Both keep the checkpoint with the best validation within-view AUC (overall AUC rewards the shortcut). 3 seeds each on a Kaggle T4. λ = 0 reproduces E1 exactly, epoch by epoch.

Validation results:

| Model | AUC AP | AUC PA | View leakage |
|---|---|---|---|
| E1 (λ = 0) | 0.804 | 0.850 | 0.799 |
| E2, 3 seeds | 0.79–0.80 | 0.825 | 0.821–0.827 |
| E4 λ = 0.3, 3 seeds | 0.803–0.805 | 0.850–0.852 | 0.445–0.494 |
| E4 λ = 1, seed 0 | 0.798 | 0.846 | 0.419 |
| E4 λ = 3, 3 seeds | 0.796–0.799 | 0.841–0.845 | 0.373–0.417 |

- **E2 keeps the bias (leakage 0.82): H2 is supported.** The view information is in the lung region, so cropping to the lungs (Aslani et al., 2022) does not help here.
- **E4 removes the leakage without losing AUC at λ = 0.3.** Stronger λ over-corrects (leakage below 0.5: healthy PA now score higher than healthy AP). The adversary only knows *opacity yes/no*, and the negatives are different patients in each view (mostly *Not Normal* in AP, half *Normal* in PA), so equalising them pushes all AP scores down.
- **λ rule.** Among λ whose within-view AUC is at most 0.01 below λ = 0, take the one with validation leakage closest to 0.5 → λ = 0.3. The first version of the rule said "lowest leakage", which assumed leakage never falls below 0.5; it was corrected on validation, before any test evaluation (see `docs/PROYECTO.md`, changelog).

### Stage 6 — Final evaluation on the test set ✅

Single pass over the test set. Seed-ensemble scores, thresholds at 90 % sensitivity set on validation, 95 % bootstrap CIs, paired differences against E1. **Success rule (fixed in advance):** Normal false-positive gap at most half of E1's, and no within-view AUC drop larger than 0.01.

| Model | AUC AP | AUC PA | View leakage | Normal FP gap | Sensitivity AP / PA | Success |
|---|---|---|---|---|---|---|
| E0 | 0.695 | 0.747 | 0.627 | +15.9 pp | 93.6 / 78.7 % | — |
| E1 | 0.817 | 0.824 | 0.785 | +15.6 pp | 96.0 / 71.8 % | reference |
| E1 + per-view threshold | 0.817 | 0.824 | 0.295* | −6.0 pp | 89.0 / 87.1 % | ✅ |
| E2 | 0.807 | 0.805 | 0.815 | +24.1 pp | 96.7 / 69.3 % | ❌ |
| **E4** (λ = 0.3) | **0.818** | **0.817** | **0.414** | **+6.0 pp** [1.7, 10.4] | 91.0 / 78.2 % | ✅ |

\* On the decision score (score minus its per-view threshold), so it reflects the threshold shift, not the model.

- **E2 fails on every metric.** PA AUC −0.019, leakage up (+0.029 [0.004, 0.056]), gap up to 24.1 pp, and its HiResCAM maps no longer point at the lesions (pointing game 0.34 in AP vs 0.48 by chance).
- **E4 succeeds and is stable** (gap 5.6–6.8 pp across seeds). Within-view AUC: AP +0.001, PA −0.006 [−0.012, −0.001]. Its explanations still point at the lesions as often as E1's (0.70 vs 0.72 in AP, 0.57 vs 0.60 in PA). Leakage over-shoots to 0.41, further than on validation.
- **The per-view threshold also succeeds**, by over-correcting: healthy PA now get more false alarms than healthy AP (14.8 % vs 8.8 %), but sensitivity becomes equal across views.

**The two fixes trade different errors:**

| Test set | Healthy patients flagged (of 1,302) | Opacities missed (of 902) |
|---|---|---|
| E1 | 75 | 85 |
| E1 + per-view threshold | 178 | 103 |
| E4 | 98 | 107 |

E4 reaches a small gap with 80 fewer false alarms than the per-view threshold and does not need the view at inference, but its sensitivity still differs between views (91 % vs 78 %). The per-view threshold equalises detection between views. Which is preferable depends on the clinical cost of a false alarm against a missed pneumonia. Both miss about 20 more opacities than E1, because part of E1's 96 % sensitivity in AP came from the shortcut.

**Answer.** The view shortcut can be removed without losing within-view performance, but not by hiding the outside of the lungs: the bias lives in the lung region itself. Deconfounding the score (E4) and recalibrating per view both work. For a global bias like this one, interventions on the image and the training were more informative than saliency maps.

## Limitations

- Single dataset; no external validation.
- *Normal* labels may be less reliable in AP (missed subtle opacities); this cannot be tested without new radiologist reads.
- E2 cannot separate lung texture from lung shape (the lung field is smaller in AP).
- Lung masks are automatic; CAM maps are coarse (7 × 7 and 14 × 14).
- The E4 adversary conditions on the binary label only, which causes the over-correction.

## References

- Adebayo, J. et al. (2018). Sanity checks for saliency maps. *NeurIPS*.
- Aslani, S. et al. (2022). Optimising chest X-rays for image analysis by identifying and removing confounding factors. arXiv:2208.10320.
- Cohen, J. P. et al. (2022). TorchXRayVision: A library of chest X-ray datasets and models. *MIDL*.
- DeGrave, A. J., Janizek, J. D. and Lee, S.-I. (2021). AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*.
- Draelos, R. L. and Carin, L. (2020). Use HiResCAM instead of Grad-CAM for faithful explanations of CNNs. arXiv:2011.08891.
- Janizek, J. D., Erion, G., DeGrave, A. J. and Lee, S.-I. (2020). An adversarial approach for the robust classification of pneumonia from chest radiographs. *ACM CHIL*.
- Oakden-Rayner, L. et al. (2020). Hidden stratification causes clinically meaningful failures in machine learning for medical imaging. *ACM CHIL*.
- Selvaraju, R. R. et al. (2017). Grad-CAM. *ICCV*.
- Zech, J. R. et al. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs. *PLOS Medicine*.
- Zhang, B. H., Lemoine, B. and Mitchell, M. (2018). Mitigating unwanted biases with adversarial learning. *AIES*.

## License

Code: MIT (to be confirmed). Data: subject to the RSNA Pneumonia Detection Challenge rules.
