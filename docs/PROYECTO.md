# Does the model look at the lungs? Diagnosing and correcting view bias in a chest X-ray classifier with explainability
 
**Final project, Explainable AI** · Master in Advanced Artificial Intelligence, ICAI · 2026/2027
**Author:** Xabier Albizu Arias
**Status:** v0.4 (15/11/2026). Stages 1–6 done. Report final (docs/report.pdf).
 
## 1. Question
 
Frontal chest X-rays come in two views. **PA** is taken standing, in the radiology room, on patients who can walk. **AP** is taken in bed with a portable machine, on patients too sick to stand. So the view is a proxy for how sick the patient is: in RSNA, lung opacity is 4× more frequent in AP (38 %) than in PA (9 %).
 
The project asks three questions about a pneumonia classifier:
 
1. Does it use the view as a shortcut?
2. Where in the image does it get the view from?
3. Can the shortcut be removed without losing diagnostic performance?
**Why it matters.** A shortcut like "looks like AP → probably opacity" works inside the training data but produces false alarms on healthy AP patients and fails when the patient mix changes (an ICU is almost all AP; an outpatient clinic is almost all PA).
 
## 2. Setup
 
- **Data:** RSNA Pneumonia Detection Challenge, 26,679 frontal images. Three classes: *Lung Opacity* (positive), *No Lung Opacity / Not Normal* (negative, other findings), *Normal* (negative, no findings). Radiologist boxes for the opacities. View, sex and age from the DICOM headers.
- **Splits:** 70/15/15 by patient, stratified by label × view, seed 42. All decisions are made on validation. The test set is used once, in Stage 6.
- **Pretrained model:** TorchXRayVision DenseNet-121 `densenet121-res224-chex`, trained only on CheXpert, so it has never seen RSNA images.
- **Training recipe (all fine-tuned models):** single-logit head initialised from the *Lung Opacity* unit; AdamW (backbone 1e-4, head 1e-3); warm-up + cosine; augmentation without horizontal flip; 12 epochs, early stopping (patience 3); 3 seeds; Kaggle T4.
## 3. Models
 
| ID | Model | Role |
|---|---|---|
| E0 | Pretrained DenseNet, *Lung Opacity* output, no training | Starting point |
| E1 | E0 fine-tuned on RSNA | **The model we explain** |
| E2 | E1 trained and evaluated on lung-only images (outside set to black) | Fix by location: remove everything outside the lungs |
| E4 | E1 trained with a conditional view adversary | Fix by independence: the score must not reveal the view, given the label |
| Per-view threshold | E1 unchanged, one threshold for AP and another for PA | Trivial post-hoc baseline, no training |
 
- **E2.** Lung masks from the TorchXRayVision segmentation model, converted to the convex hull of each lung and dilated 5 px, so dense consolidations and peripheral lesions are kept. The 1.9 % of masks that look wrong are replaced by the mean hull.
- **E4.** A small network tries to predict the view from E1's logit and the true label. A gradient reversal layer trains E1 to defeat it, so the score carries no view information beyond what the label explains (Zhang et al., 2018; applied to this exact confounder by Janizek et al., 2020). The strength λ was chosen on validation (section 5).
- E2 and E4 keep the checkpoint with the best validation **within-view AUC**, because overall AUC rewards the shortcut.
- **Dropped:** E3 (*Right for the Right Reasons*, penalising attributions outside the lungs) once Stage 4 showed the bias is not outside the lungs; view-balanced reweighting, which Janizek et al. (2020) found ineffective for this confounder.
## 4. Metrics (frozen since Stage 3)
 
| # | Metric | Question it answers | Goal for a fix |
|---|---|---|---|
| M1 | AUC within AP and within PA | Does it still detect opacity well? | Neither drops by more than 0.01 vs E1 |
| M2 | **View leakage**: among *Normal* studies, AUC of the score for AP vs PA | Does the score reveal the view in healthy patients? (0.5 = no) | Move towards 0.5 |
| M3 | **Normal false-positive gap**: % of Normal AP flagged − % of Normal PA flagged, at each model's 90 %-sensitivity threshold (set on validation) | Do healthy AP patients get more false alarms? | At most half of E1's gap |
 
A fix **succeeds** if it meets M1 and M3. Results are the mean logit of the 3 seeds, with 95 % bootstrap CIs (2,000 resamples) and paired bootstrap against E1.
 
**Why not the usual metric.** Within-view AUC only compares patients of the same view, so it cannot see a constant "AP bonus". M2 and M3 compare across views, which is where the bias shows.
 
## 5. Findings
 
### Stage 1–2: the shortcut is available (test)
 
- AP has 38 % opacity vs 9 % in PA, and only 13 % of AP studies are Normal vs 50 % of PA.
- A model with only view, sex and age (B1) reaches overall AUC 0.727 but 0.55 within each view: it is pure shortcut.
- E0 (no training): overall AUC 0.779, AP 0.695, PA 0.747.
### Stage 3: fine-tuning creates the bias (test)
 
- E1 is a much better classifier: overall AUC 0.865 [0.852, 0.877], AP 0.817, PA 0.824. Seeds agree (std ≤ 0.001).
- **But it depends on the view.** Leakage among Normal studies goes from 0.627 [0.587, 0.666] in E0 to **0.785 [0.755, 0.814]** in E1 (paired difference +0.158 [0.126, 0.190]; seeds 0.780, 0.790, 0.784).
- **Clinical impact:** at a 90 %-sensitivity threshold, **18.4 % of Normal AP studies are flagged vs 2.8 % of Normal PA** (M3 = 15.6 pp). A healthy AP patient is 6.6× more likely to get a false alarm.
### Stage 4: where the bias comes from (validation)
 
- **Explanations were checked first.** Grad-CAM and HiResCAM pass the parameter-randomisation sanity check; Integrated Gradients fails and was dropped.
- **Heatmaps do not settle it.** Grad-CAM puts much of the attribution outside the lungs; HiResCAM puts it inside. HiResCAM does point at the lesions (pointing game 0.72 in AP vs 0.46 by chance).
- **Intervening on the image does.** Blurring everything outside the lungs (which removes text and cables) leaves leakage unchanged (0.794 → 0.790). Showing only the lungs on a black background lowers it to 0.70, but within-view AUC drops 0.14, so the input is too unusual for E1 and the test is inconclusive. E2 decides.
- The view is linearly readable from the embedding of both E0 and E1 (probe AUC ≈ 0.998). What changes with fine-tuning is that the head uses it: the mean logit gap between Normal AP and Normal PA grows from 0.76 to 1.22.
### Stage 5: fixes (validation)
 
| Model | AUC AP | AUC PA | Leakage (M2) | Overall AUC |
|---|---|---|---|---|
| E1 (reference) | 0.804 | 0.850 | 0.799 | 0.869 |
| E2, 3 seeds | 0.79–0.80 | 0.825 | 0.821–0.827 | 0.857 |
| E4, λ = 0.3, seed 0 | 0.803 | 0.850 | **0.466** | 0.858 |
| E4, λ = 1, seed 0 | 0.798 | 0.846 | 0.419 | 0.837 |
| E4, λ = 3, 3 seeds | 0.796–0.799 | 0.841–0.845 | 0.373–0.417 | 0.822 |
 
- **E2 does not remove the bias.** With only the lungs visible, leakage stays at 0.82. The lung region is sufficient to read the view (H2 in this sense), and fine cues outside the lungs (text, cables) are not needed; coarse cues outside (framing, borders, body outline) are not ruled out. Either way, the lung-cropping fix of Aslani et al. (2022) does not apply here. E2 is kept as the diagnostic test, not as a fix.
- **E4 removes the leakage without losing within-view AUC** at λ = 0.3.
- **Stronger λ over-corrects:** leakage falls below 0.5, which means healthy PA studies now score higher than healthy AP ones. The reason: the adversary only knows *opacity yes/no*. AP negatives are mostly *Not Normal* (sicker patients), PA negatives are half *Normal*. Making the two negative groups look alike pushes all AP scores down, so Normal AP ends below Normal PA. The negative class hides two subgroups that differ by view (hidden stratification).
- **λ choice.** Rule: among λ > 0 whose within-view AUC is at most 0.01 below λ = 0, take the one with validation leakage closest to 0.5 → **λ = 0.3**.
- **Check:** λ = 0 reproduces E1 seed 0 exactly, epoch by epoch, so every model is compared with the same code.
### Stage 6: final evaluation (test, used once)
 
Seed-ensemble scores, thresholds at 90 % sensitivity set on validation, 95 % bootstrap CIs, paired differences against E1.
 
| Model | AUC AP (M1) | AUC PA (M1) | Leakage (M2) | Normal FP gap (M3) | Sensitivity AP / PA | Success |
|---|---|---|---|---|---|---|
| E1 | 0.817 | 0.824 | 0.785 | +15.6 pp | 96.0 / 71.8 % | reference |
| E1 + per-view threshold | 0.817 | 0.824 | 0.295* | −6.0 pp | 89.0 / 87.1 % | yes |
| E2 | 0.807 | 0.805 | 0.815 | +24.1 pp | 96.7 / 69.3 % | no |
| E4 (λ = 0.3) | 0.818 | 0.817 | 0.414 | **+6.0 pp** [1.7, 10.4] | 91.0 / 78.2 % | **yes** |
 
\* On the decision score (score minus its per-view threshold).
 
- **E1 reproduces Stage 3 exactly**, and local validation metrics match the Kaggle logs.
- **E2 fails on every metric**: PA AUC −0.019, leakage up (+0.029 [0.004, 0.056]), gap 24.1 pp, and its HiResCAM maps stop pointing at the lesions (0.34 in AP vs 0.48 by chance).
- **E4 succeeds**: gap 15.6 → 6.0 pp, within-view AUC AP +0.001 and PA −0.006 [−0.012, −0.001], stable across seeds (5.6–6.8 pp). Its explanations still point at the lesions as often as E1's (0.70 vs 0.72 in AP). Leakage over-shoots to 0.41, further than on validation.
- **The per-view threshold also succeeds**, by over-correcting (healthy PA now flagged more often than healthy AP, 14.8 % vs 8.8 %) while equalising sensitivity between views.
- **The two fixes trade different errors.** Healthy patients flagged (of 1,302): E1 75, per-view threshold 178, E4 98. Opacities missed (of 902): 85, 103, 107. E4 needs no view at inference and gives far fewer false alarms; the per-view threshold equalises detection between views. The choice depends on the clinical cost of each error. Both miss about 20 more opacities than E1, because part of E1's AP sensitivity came from the shortcut.
**Answer to the question.** The view shortcut can be removed without losing within-view performance, but not by hiding the outside of the lungs: the view can be read from the whole image, in coarse features both inside and outside the lungs. Deconfounding the score and recalibrating per view both work, with different trade-offs.
 
### Hypotheses: outcome
 
| Hypothesis | Outcome |
|---|---|
| H1: bias from cues outside the lungs (text, cables, borders) | **Rejected.** Removing them changes nothing (Stage 4, E2). |
| H2: bias from the lung region itself (AP projection physics, lung shape) | **Supported.** Lung-only training keeps leakage at 0.82. |
| H3: *Normal* labels less reliable in AP | Not testable without new radiologist reads. Limitation. |
 
## 6. What remains
 
The report. No model, metric or rule changes after Stage 6.
 
## 7. Limitations
 
- Single dataset; no external validation.
- H3 (label noise in Normal AP) cannot be ruled out.
- E2 cannot separate lung texture from lung shape: the mask itself is smaller in AP (area 0.28 vs 0.32). Both count as H2.
- Lung masks are automatic (1.9 % flagged as wrong).
- Grad-CAM works at 7 × 7 resolution, and a heatmap on the lungs does not prove the model uses the right feature. For a global bias like this one, image interventions were more informative than saliency maps.
- The E4 adversary conditions on the binary label only, which causes the over-correction above.
- The λ rule was corrected after seeing the validation grid (section 8). Test was not used for it.
- On test, E4's leakage over-shoots more than on validation (0.41 vs 0.45–0.49).
## 8. Changelog
 
| Version | Date | Change |
|---|---|---|
| v0.1 | 2026-11-11 | Initial proposal (Spanish). |
| v0.2 | 2026-11-12 | English. Replaced the within-view AUC drop, which cannot see this bias, with M1–M3. Pre-registered H1–H3. |
| v0.3 | 2026-11-14 | Rewritten as one linear account with Stage 4–5 results. E3 and reweighting dropped; E4 redefined as the conditional adversary; per-view threshold baseline added; E2 uses lung hulls; E2/E4 select checkpoints on within-view AUC. **λ rule corrected** from "lowest leakage" to "leakage closest to 0.5" after the validation grid showed leakage below 0.5 (over-correction). Decided on validation, before any test evaluation. |
| v0.4 | 2026-11-15 | Stage 6 results added (single test pass). |
 
## 9. References
 
- Adebayo, J. et al. (2018). Sanity checks for saliency maps. *NeurIPS*.
- Aslani, S. et al. (2022). Optimising chest X-rays for image analysis by identifying and removing confounding factors. arXiv:2208.10320.
- Cohen, J. P. et al. (2022). TorchXRayVision: A library of chest X-ray datasets and models. *MIDL*.
- DeGrave, A. J., Janizek, J. D. and Lee, S.-I. (2021). AI for radiographic COVID-19 detection selects shortcuts over signal. *Nature Machine Intelligence*.
- Draelos, R. L. and Carin, L. (2020). Use HiResCAM instead of Grad-CAM for faithful explanations of CNNs. arXiv:2011.08891.
- Geirhos, R. et al. (2020). Shortcut learning in deep neural networks. *Nature Machine Intelligence*.
- Janizek, J. D., Erion, G., DeGrave, A. J. and Lee, S.-I. (2020). An adversarial approach for the robust classification of pneumonia from chest radiographs. *ACM CHIL*.
- Oakden-Rayner, L. et al. (2020). Hidden stratification causes clinically meaningful failures in machine learning for medical imaging. *ACM CHIL*.
- Selvaraju, R. R. et al. (2017). Grad-CAM. *ICCV*.
- Shih, G. et al. (2019). Augmenting the NIH chest radiograph dataset with expert annotations of possible pneumonia. *Radiology: AI*.
- Zech, J. R. et al. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs. *PLOS Medicine*.
- Zhang, B. H., Lemoine, B. and Mitchell, M. (2018). Mitigating unwanted biases with adversarial learning. *AIES*.
 