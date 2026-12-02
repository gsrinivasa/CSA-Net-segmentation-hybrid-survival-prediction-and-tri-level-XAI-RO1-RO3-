# ---- Independent evaluators (standard BraTS definitions) ----
import os, re, glob, numpy as np, pandas as pd, nibabel as nib
from scipy.ndimage import binary_erosion, generate_binary_structure, distance_transform_edt

BRATS_MISSING_HD95 = 373.1287  # value BraTS uses when one mask is empty and the other is not

def regions(lbl):
    lbl = lbl.copy(); lbl[lbl == 3] = 4          # some pipelines store ET as 3
    return {"WT": lbl > 0, "TC": np.isin(lbl, [1, 4]), "ET": lbl == 4}

def dice(p, g):
    sp, sg = p.sum(), g.sum()
    if sp == 0 and sg == 0: return 1.0
    return 2.0 * np.logical_and(p, g).sum() / (sp + sg)

def _surface(m):
    return m & ~binary_erosion(m, structure=generate_binary_structure(3, 1))

def hd95(p, g, spacing=(1, 1, 1)):
    if p.sum() == 0 and g.sum() == 0: return 0.0
    if p.sum() == 0 or g.sum() == 0: return BRATS_MISSING_HD95
    sp, sg = _surface(p), _surface(g)
    d_to_g = distance_transform_edt(~sg, sampling=spacing)[sp]
    d_to_p = distance_transform_edt(~sp, sampling=spacing)[sg]
    return float(np.percentile(np.hstack([d_to_g, d_to_p]), 95))

def find_cases(data_root):
    """Return {case_id: case_dir} for every case folder under data_root (BraTS 2019/2020 or UCSF-PDGM)."""
    out = {}
    for pat in SEG_PATTERNS:
        for seg in glob.glob(os.path.join(data_root, "**", pat), recursive=True):
            out.setdefault(canon(os.path.basename(os.path.dirname(seg))), os.path.dirname(seg))
    return dict(sorted(out.items()))

def find_pred(pred_dir, cid):
    for ext in (".nii.gz", ".nii"):
        if os.path.exists(os.path.join(pred_dir, cid + ext)): return os.path.join(pred_dir, cid + ext)
    hits = [f for f in glob.glob(os.path.join(pred_dir, "**", f"*{cid}*.nii*"), recursive=True)
            if not re.search(r"_(flair|t1|t1ce|t2)\.nii(\.gz)?$", f) and not re.search(r"(_seg|Segm)\.nii(\.gz)?$", f)]
    return hits[0] if hits else None

def evaluate_segmentation(data_root, pred_dir, out_csv=None):
    rows = []
    for cid, cdir in find_cases(data_root).items():
        pf = find_pred(pred_dir, cid)
        if pf is None: continue
        gimg = nib.load(seg_file(cdir))
        g = np.asarray(gimg.dataobj).astype(np.int16)
        p = np.asarray(nib.load(pf).dataobj).astype(np.int16)
        if p.shape != g.shape:
            rows.append({"case": cid, "error": f"shape {p.shape} vs GT {g.shape}"}); continue
        sp = gimg.header.get_zooms()[:3]
        R_p, R_g = regions(p), regions(g)
        r = {"case": cid}
        for k in ("ET", "TC", "WT"):
            r[f"Dice_{k}"] = dice(R_p[k], R_g[k]); r[f"HD95_{k}"] = hd95(R_p[k], R_g[k], sp)
        rows.append(r)
    df = pd.DataFrame(rows)
    if out_csv: df.to_csv(out_csv, index=False)
    return df

def summarise_segmentation(df):
    cols = [c for c in df.columns if c.startswith(("Dice_", "HD95_"))]
    return df[cols].agg(["mean", "std", "median"]).T.round(4)

# ---- Survival (RO2) ----
SHORT_DAYS, LONG_DAYS = 304.2, 456.3   # 10 and 15 months (BraTS classes)

def os_class(days):
    return np.where(days < SHORT_DAYS, "SHORT", np.where(days <= LONG_DAYS, "MEDIUM", "LONG"))

SEG_PATTERNS = ("*_seg.nii*", "*Segm.nii*", "*tumor_segmentation.nii*")   # BraTS / BraTS20_Training_355 / UCSF-PDGM

def canon(cid):
    """One ID per patient: UCSF-PDGM-0004_nifti, UCSF-PDGM-004 -> UCSF-PDGM-0004. BraTS IDs are unchanged."""
    m = re.match(r"(?i)UCSF-PDGM-0*(\d+)", str(cid).strip())
    return f"UCSF-PDGM-{int(m.group(1)):04d}" if m else str(cid).strip()

def find_survival_csv(data_root):
    """BraTS 2019: survival_data.csv · BraTS 2020: survival_info.csv · UCSF-PDGM: *metadata*.csv (searched here and one level up)."""
    for root in (data_root, os.path.dirname(data_root.rstrip("/"))):
        for name in ("survival_info.csv", "survival_data.csv", "*metadata*.csv"):
            hits = [h for h in glob.glob(os.path.join(root, "**", name), recursive=True) if "glossary" not in h.lower()]
            if hits: return sorted(hits)[-1]
    raise FileNotFoundError("No survival CSV (survival_info.csv / survival_data.csv / *metadata*.csv) near " + data_root)

def seg_file(case_dir):
    for pat in SEG_PATTERNS:
        f = glob.glob(os.path.join(case_dir, pat))
        if f: return f[0]
    raise FileNotFoundError("no tumour segmentation in " + case_dir)

def load_survival_csv(path):
    """Columns out: case, Age, ResectionStatus (GTR / STR / NaN), OS_days, event (1 = died), plus Grade and IDH for UCSF-PDGM."""
    s = pd.read_csv(path)
    known = ("brats20id", "brats19id", "brats_2020_subject_id", "id")
    idc = next((c for c in s.columns if c.strip().lower() in known), None) or [c for c in s.columns if re.search(r"id", c, re.I)][0]
    s = s.rename(columns={idc: "case"}); s["case"] = s["case"].map(canon)
    if "Age" not in s:
        agec = next((c for c in s.columns if c.strip().lower().startswith("age")), None)
        if agec: s = s.rename(columns={agec: "Age"})
    for c in ("Extent_of_Resection", "EOR"):
        if c in s: s = s.rename(columns={c: "ResectionStatus"})
    if "ResectionStatus" in s:   # GTR / STR kept; biopsy, NA and blanks -> missing (encoded as 'NA' downstream)
        r = s["ResectionStatus"].astype(str).str.strip().str.upper()
        s["ResectionStatus"] = np.where(r.isin(["GTR", "STR"]), r, np.nan)
    survc = next((c for c in s.columns if c.strip().lower().startswith("survival")), None) or \
            next((c for c in s.columns if c.strip().upper() == "OS"), None)       # Survival (2019) / Survival_days (2020) / OS (UCSF)
    raw = s[survc].astype(str)
    s["OS_days"] = pd.to_numeric(raw.str.extract(r"(\d+\.?\d*)")[0], errors="coerce")
    deadc = next((c for c in s.columns if "dead" in c.lower()), None)            # UCSF: '1-dead 0-alive'
    s["event"] = (pd.to_numeric(s[deadc], errors="coerce").fillna(0) == 1).astype(int) if deadc else \
                 (~raw.str.contains("ALIVE", case=False)).astype(int)
    gc = next((c for c in s.columns if "grade" in c.lower()), None)
    if gc: s["Grade"] = pd.to_numeric(s[gc], errors="coerce")
    ic = next((c for c in s.columns if c.strip().upper() == "IDH"), None)
    if ic: s["IDH"] = s[ic].astype(str)
    return s

def evaluate_survival(surv_csv, pred_csv):
    from lifelines.utils import concordance_index
    from scipy.stats import spearmanr
    s = load_survival_csv(surv_csv)
    p = pd.read_csv(pred_csv)
    idc = [c for c in p.columns if re.search(r"id|case", c, re.I)][0]
    df = s.merge(p.rename(columns={idc: "case"}), on="case").dropna(subset=["OS_days"])
    res = {"n_cases": len(df)}
    if "pred_days" in df:
        res["accuracy_3class"] = float((os_class(df.pred_days) == os_class(df.OS_days)).mean())
        res["MAE_days"] = float(np.abs(df.pred_days - df.OS_days).mean())
        res["MSE"] = float(((df.pred_days - df.OS_days) ** 2).mean())
        res["SpearmanR"] = float(spearmanr(df.pred_days, df.OS_days).correlation)
        res["C_index"] = float(concordance_index(df.OS_days, df.pred_days, df.event))
    if "pred_class" in df:
        res["accuracy_3class_from_class"] = float((df.pred_class.str.upper() == os_class(df.OS_days)).mean())
    if "risk" in df:   # higher risk = shorter survival
        res["C_index_from_risk"] = float(concordance_index(df.OS_days, -df.risk, df.event))
    return res, df


def score_arrays(p, g, spacing=(1, 1, 1)):
    """Dice and HD95 for ET / TC / WT from two label arrays (labels 1, 2 and 4, or 3 for ET)."""
    R_p, R_g = regions(np.asarray(p)), regions(np.asarray(g)); r = {}
    for k in ("ET", "TC", "WT"):
        r[f"Dice_{k}"] = dice(R_p[k], R_g[k]); r[f"HD95_{k}"] = hd95(R_p[k], R_g[k], spacing)
    return r
