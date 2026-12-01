# RRM3 — RO1 · RO2 · RO3 implementation (Colab)

**Scholar:** G Srinivasa Rao (22EG305A02) · Dept. of CSE, Anurag University
**Thesis:** Design and Development of a Deep Learning Framework for Brain Tumor Segmentation and Survival Prediction with Explainable AI

This folder holds the code that runs all three research objectives end to end on BraTS 2020 in Google Colab:

| Objective | What it does |
|---|---|
| **RO1** CSA-Net | 2.5D segmentation: shared EfficientNet-B0 encoder, Cross-Slice + In-Slice Attention, ViT bottleneck, transposed-conv decoder; 5-fold CV; Dice / HD95 for ET, TC, WT |
| **RO2** Hybrid survival | 12-space radiomics on CSA-Net masks → LASSO → SHAP (k = 42) → XGBoost + DeepSurv late fusion; stratified 5-fold CV |
| **RO3** Tri-level XAI | Global and per-patient SHAP, LIME agreement, faithfulness test, spatial SHAP on MRI |

## Folder structure

```
rrm3_colab/
├── notebooks/
│   └── RRM3_RO1_RO2_RO3_BraTS2020_Colab.ipynb   # runs everything in Colab
├── rro/
│   ├── data.py        # data discovery, pre-processing, caching         (76 lines)
│   ├── ro1.py         # CSA-Net model, training, inference              (132 lines)
│   ├── evalcore.py    # BraTS metrics (Dice, HD95) and survival metrics (97 lines)
│   ├── radiomics.py   # 12-space radiomic features                      (76 lines)
│   ├── ro2.py         # LASSO → SHAP selection, XGBoost + DeepSurv      (176 lines)
│   └── ro3.py         # SHAP, LIME, faithfulness, spatial SHAP overlay  (71 lines)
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

1. Put the BraTS 2020 training data in Google Drive (folder with `BraTS20_Training_xxx/` and `survival_info.csv`).
2. Open `notebooks/RRM3_RO1_RO2_RO3_BraTS2020_Colab.ipynb` in Google Colab → **Runtime → Change runtime type → T4 GPU**.
3. In the settings cell, set `DATA_ROOT_OVERRIDE` to the dataset path, e.g.
   `/content/drive/MyDrive/BRATS/BraTS2020_TrainingData/MICCAI_BraTS2020_TrainingData`
4. **Runtime → Run all** with `QUICK_TEST = True` (about 20–40 min, checks everything), then set `QUICK_TEST = False` and run again for the full results.
5. All outputs are saved to Google Drive → `RRM3_outputs/` (`RESULTS_SUMMARY.csv` collects the headline numbers).

The notebook writes the `rro/` modules itself, so it runs on its own; this folder keeps the same modules as readable source files.

## Data

- BraTS 2020: https://www.med.upenn.edu/cbica/brats2020/ (registration required). MRI data is **not** stored in this repository.
- UCSF-PDGM (external validation): https://doi.org/10.7937/tcia.bdgf-8v37
