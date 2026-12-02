# RRM3 — RO1 · RO2 · RO3 implementation (Colab)

**Scholar:** G Srinivasa Rao (22EG305A02) · Dept. of CSE, Anurag University
**Thesis:** Design and Development of a Deep Learning Framework for Brain Tumor Segmentation and Survival Prediction with Explainable AI

This folder holds the code that runs all three research objectives end to end in Google Colab on three datasets:
**BraTS 2020** (development, 5-fold CV), **BraTS 2019** (second benchmark, separate 5-fold CV) and **UCSF-PDGM** (external test of the frozen BraTS 2020 models).

| Objective | What it does |
|---|---|
| **RO1** CSA-Net | 2.5D segmentation: shared EfficientNet-B0 encoder, Cross-Slice + In-Slice Attention, ViT bottleneck, transposed-conv decoder; 5-fold CV; Dice / HD95 for ET, TC, WT |
| **RO2** Hybrid survival | 12-space radiomics on CSA-Net masks → LASSO → SHAP (k = 42) → XGBoost + DeepSurv late fusion; stratified 5-fold CV |
| **RO3** Tri-level XAI | Global and per-patient SHAP, LIME agreement, faithfulness test, spatial SHAP on MRI |

## Folder structure

```
rrm3_colab/
├── notebooks/
│   ├── RRM3_1_BraTS2020_Colab.ipynb   # development: 5-fold CV (run first)
│   ├── RRM3_2_BraTS2019_Colab.ipynb   # second benchmark: separate 5-fold CV
│   └── RRM3_3_UCSF-PDGM_Colab.ipynb   # external test of the frozen BraTS 2020 models
├── rro/
│   ├── data.py        # data discovery, pre-processing, caching         (109 lines)
│   ├── ro1.py         # CSA-Net model, training, inference, ensemble    (159 lines)
│   ├── evalcore.py    # BraTS metrics (Dice, HD95), survival CSV loaders (146 lines)
│   ├── radiomics.py   # 12-space radiomic features                      (84 lines)
│   ├── ro2.py         # LASSO → SHAP selection, XGBoost + DeepSurv      (195 lines)
│   └── ro3.py         # SHAP, LIME, faithfulness, spatial SHAP overlay  (78 lines)
├── requirements.txt
└── README.md
```

## Where the code on the PPT slides lives (RO1)

| PPT slide | Topic | File · class / function |
|---|---|---|
| 10 | Pre-processing & 2.5D input | `rro/data.py` · `_norm()` (line 19), `preprocess_case()` (line 27) · `rro/ro1.py` · `stack_slices()` (line 77), `SliceDataset.__getitem__()` (line 87) |
| 11 | Cross-Slice & In-Slice Attention | `rro/ro1.py` · `SliceAttention` (line 8), `CSANet.attend()` (line 47) |
| 12 | CSA-Net architecture | `rro/ro1.py` · `Up` (line 19), `CSANet` (line 31) |
| 13 | Training loop | `rro/ro1.py` · `dice_ce_loss()` (line 99), `train_fold()` (line 107) |
| 14 | Inference & BraTS evaluation | `rro/ro1.py` · `predict_case()` (line 131) · `rro/evalcore.py` · `regions()` (line 7), `dice()` (line 11), `hd95()` (line 19) |

The slides show simplified excerpts of these functions; class and method names are the same.

## How to run

1. Put the datasets in Google Drive; in each notebook's settings cell, check the folder path.
2. Open a notebook in Google Colab → **Runtime → Change runtime type → T4 GPU** → **Runtime → Run all** (first with `QUICK_TEST = True`, then `False`).
3. Order: **Notebook 1 (BraTS 2020) first**; **Notebook 3 (UCSF-PDGM)** after it, with the same `QUICK_TEST` value (it loads the BraTS 2020 fold models and `ro2/final_model.pkl`); **Notebook 2 (BraTS 2019)** at any time.
4. The last cell of every notebook, **Compare datasets**, writes `RRM3_outputs/COMPARISON_full.csv` / `.png` from whichever notebooks have finished.

| Notebook | Protocol | Outputs |
|---|---|---|
| 1 · BraTS 2020 | 5-fold CV for RO1–RO3; final model saved for external testing | `RRM3_outputs/BraTS2020_full/` |
| 2 · BraTS 2019 | Separate 5-fold CV, retrained (overlaps BraTS 2020, so never used as a test set) | `RRM3_outputs/BraTS2019_full/` |
| 3 · UCSF-PDGM | External test: 5-fold CSA-Net ensemble + frozen survival model; no training or tuning. RO2 cohorts: all grades, WHO grade 4 (primary), grade 4 IDH-wildtype | `RRM3_outputs/UCSF-PDGM_full/` |

Each notebook writes the `rro/` modules itself, so it runs on its own; this folder keeps the same modules as readable source files.

## Data

- BraTS 2020: https://www.med.upenn.edu/cbica/brats2020/ (registration required). MRI data is **not** stored in this repository.
- BraTS 2019: https://www.med.upenn.edu/cbica/brats2019/ (folder with `HGG/`, `LGG/` and `survival_data.csv`).
- UCSF-PDGM (external validation): https://doi.org/10.7937/tcia.bdgf-8v37 — per case only `*_T1`, `*_T1c`, `*_T2`, `*_FLAIR`, `*_tumor_segmentation` and `*_brain_segmentation` are needed, plus `UCSF-PDGM-metadata_v2.csv`. UCSF-PDGM cases were part of BraTS 2021 training data, so BraTS 2021 is not used anywhere in this project.
