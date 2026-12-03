# RRM3 — RO1 · RO2 · RO3 implementation (Colab)

**Scholar:** G Srinivasa Rao (22EG305A02) · Dept. of CSE, Anurag University
**Thesis:** Design and Development of a Deep Learning Framework for Brain Tumor Segmentation and Survival Prediction with Explainable AI

This folder holds the code that runs all three research objectives end to end in Google Colab on three datasets:
**BraTS 2020** (development, 5-fold CV), **BraTS 2019** (second benchmark, separate 5-fold CV) and **UCSF-PDGM** (external test of the frozen BraTS 2020 models).

| Objective | What it does |
|---|---|
| **RO1** CSA-Net | 2.5D segmentation: shared EfficientNet-B0 encoder, Cross-Slice + In-Slice Attention, ViT bottleneck, transposed-conv decoder; 5-fold CV; Dice / HD95 for ET, TC, WT |
| **RO2** Fusion survival model | 12-space radiomics on the CSA-Net masks → LASSO → SHAP (42 features) **+** attention-gated VGG16 deep branch (7-channel input: 4 MRI + ET/TC/WT masks, 8 slices, 128 × 128; gates on blocks 3–4; ET/TC/WT region pooling; gated-attention slice pooling) **+** age and extent of resection → branch-weighted fusion → **discrete-time survival head** (K = 10 intervals at OS quantiles) → S(t), OS days, risk class |
| **RO3** Tri-level XAI | Level 1: CSA-Net attention rollout · Level 2: SHAP (main) + LIME (cross-check) on the fused inputs of the survival head · Level 3: attention-gate maps × Grad-CAM (VGG16 block 5) on the MRI · checks: SHAP–LIME agreement, deletion / insertion against a random baseline, C-index masking test, attention-gate vs Grad-CAM ρ, Grad-CAM mass inside the tumour |

**What changed in this version (RO2 and RO3):** the XGBoost + DeepSurv late fusion was replaced by the attention-gated VGG16 fusion model with a discrete-time survival head, as on the PR-III slides. Censored patients are now used for training and for the C-index. RO3 now explains the 1-year death risk R = 1 − S(365) of that model instead of the XGBoost SHORT-class output. RO1 and the data pipeline are unchanged.

## Folder structure

```
├── notebooks/
│   ├── RRM3_1_BraTS2020_Colab.ipynb   # development: 5-fold CV (run first); saves the final model for UCSF-PDGM
│   ├── RRM3_2_BraTS2019_Colab.ipynb   # second benchmark: separate 5-fold CV
│   └── RRM3_3_UCSF-PDGM_Colab.ipynb   # external test of the frozen BraTS 2020 models
├── rro/
│   ├── data.py        # data discovery, pre-processing, caching (BraTS 2019 / 2020 / UCSF-PDGM)
│   ├── ro1.py         # CSA-Net model, training, inference, ensemble
│   ├── evalcore.py    # BraTS metrics (Dice, HD95), survival CSV loaders for the three datasets
│   ├── radiomics.py   # 12-space radiomic features
│   ├── ro2_net.py     # attention-gated VGG16 (+ ResNet50 / DenseNet121 for the ablation), pooling, fusion, survival head
│   ├── ro2.py         # RO2 inputs, LASSO → SHAP selection, discrete-time loss, training, metrics, 5-fold CV + ablation
│   └── ro3.py         # attention rollout, SHAP, LIME, agreement, Grad-CAM × attention gate, faithfulness tests, figures
├── requirements.txt
└── README.md
```

## Where the methods on the PPT slides live

| PPT slide | Topic | File · class / function |
|---|---|---|
| 13–14 | RO1 CSA-Net, training, inference, metrics | `ro1.py` · `SliceAttention`, `CSANet.attend()`, `CSANet`, `dice_ce_loss()`, `train_fold()`, `predict_case()` · `evalcore.py` · `dice()`, `hd95()` |
| 15 | RO2 architecture, 7-channel input | `ro2.py` · `build_deep_input()` · `ro2_net.py` · `FusionSurvivalNet` |
| 15 | Radiomic branch, LASSO → SHAP (42) | `radiomics.py` · `case_features()` · `ro2.py` · `stage1_lasso()`, `stage2_shap()`, `Prep` |
| 16 | VGG16 modifications, attention gates | `ro2_net.py` · `Backbone` (vgg16_bn, 3 → 7 channels, FC removed, blocks 1–2 frozen), `AttentionGate` |
| 17 | Region pooling, gated slice pooling, fusion | `ro2_net.py` · `region_pool()`, `GatedAttnPool`, `FusionSurvivalNet.fuse_head()` |
| 17–18 | Discrete-time survival: hazards, S(t), NLL, OS = median | `ro2.py` · `dt_nll()`, `survival()`, `S_at()`, `median_days()` |
| 18 | Algorithm 1 and training settings | `ro2.py` · `train_model()` (Adam 1e-4, ≤ 100 epochs, early stopping, flip / rotate / intensity augmentation) |
| 22–25 | C-index, time-dependent AUC, IBS, calibration, KM, confusion matrix, ablation | `ro2.py` · `metrics()`, `td_auc()`, `ibs()`, `calibration_table()`, `logrank_p()`, `confusion()`, `run_cv()`, `VARIANTS`, `paired_test()` |
| 19–20 | RO3 tri-level XAI, Algorithm 2 | `ro3.py` · `attention_rollout()`, `HeadExplainer`, `shap_values()`, `lime_values()`, `spatial_maps()` |
| 29–32 | Agreement, faithfulness, spatial output | `ro3.py` · `agreement()`, `region_scores()`, `feature_deletion_insertion()`, `cindex_masking_test()`, `spatial_deletion_insertion()`, `spatial_figure()` |

One detail differs slightly from slide 16: the new 7-channel first convolution of VGG16 stays trainable (its extra channels have no ImageNet weights); the rest of blocks 1–2 is frozen.

## How to run

1. Put the datasets in Google Drive; in each notebook's settings cell, check the folder path.
2. Open a notebook in Google Colab → **Runtime → Change runtime type → T4 GPU** → **Runtime → Run all** (first with `QUICK_TEST = True`, then `False`).
3. Order: **Notebook 1 (BraTS 2020) first**; **Notebook 3 (UCSF-PDGM)** after it, with the same `QUICK_TEST` value (it loads the BraTS 2020 CSA-Net fold models and `ro2/final_model.pt`); **Notebook 2 (BraTS 2019)** at any time.
4. If Colab disconnects, **Run all** again: RO1 predictions, RO2 inputs, fold models (`ro2/models/fold*.pt`) and finished ablation runs are reloaded from Drive.
5. The last cell of every notebook, **Compare datasets**, writes `RRM3_outputs/COMPARISON_full.csv` / `.png` from whichever notebooks have finished.

| Notebook | Protocol | Outputs |
|---|---|---|
| 1 · BraTS 2020 | 5-fold CV for RO1–RO3; ablation (7 one-change variants); final model saved for external testing | `RRM3_outputs/BraTS2020_full/` |
| 2 · BraTS 2019 | Separate 5-fold CV, retrained (overlaps BraTS 2020, so never used as a test set) | `RRM3_outputs/BraTS2019_full/` |
| 3 · UCSF-PDGM | External test: 5-fold CSA-Net ensemble + frozen fusion model; no training or tuning. RO2 cohorts: all grades, WHO grade 4 (primary), grade 4 IDH-wildtype | `RRM3_outputs/UCSF-PDGM_full/` |

Settings that matter for RO2 / RO3 (settings cell): `RO2_CFG` (intervals K, slices, crop size, backbone, learning rate, epochs, patience, batch), `RUN_ABLATION` (about 3–4 extra hours on a T4), `RO3_N_SHAP`, `RO3_N_SPATIAL`.

Main RO2 / RO3 output files: `ro2/table_folds.csv` (per-fold C-index, AUC, IBS, accuracy), `ro2/summary.csv`, `ro2/confusion_pooled.csv`, `ro2/calibration_1yr.csv`, `ro2/ablation.csv` + `ablation_paired_tests.csv`, `ro2/km_calibration_folds.png`; `ro3/shap_lime_agreement.csv`, `ro3/cindex_masking.csv`, `ro3/spatial_deletion_insertion.csv`, `ro3/sanity_check.csv`, `ro3/global_shap_top15.png`, `ro3/shap_beeswarm_*.png`, `ro3/shap_lime_<case>.png`, `ro3/spatial_<case>.png`, plus `RESULTS_SUMMARY.csv` per dataset.

Each notebook writes the `rro/` modules itself, so it runs on its own; this folder keeps the same modules as readable source files.

## Data

- BraTS 2020: https://www.med.upenn.edu/cbica/brats2020/ (registration required). MRI data is **not** stored in this repository.
- BraTS 2019: https://www.med.upenn.edu/cbica/brats2019/ (folder with `HGG/`, `LGG/` and `survival_data.csv`).
- UCSF-PDGM (external validation): https://doi.org/10.7937/tcia.bdgf-8v37 — per case only `*_T1`, `*_T1c`, `*_T2`, `*_FLAIR`, `*_tumor_segmentation` and `*_brain_segmentation` are needed, plus `UCSF-PDGM-metadata_v2.csv`. UCSF-PDGM cases were part of BraTS 2021 training data, so BraTS 2021 is not used anywhere in this project.
