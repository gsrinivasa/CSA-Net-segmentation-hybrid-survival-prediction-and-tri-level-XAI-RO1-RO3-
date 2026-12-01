"""Radiomic features on 12 spaces = 4 MRI sequences x 3 sub-regions (ET, TC, WT), plus 3D shape per region.
Definitions follow PyRadiomics/IBSI conventions; computed with numpy / scipy / scikit-image so nothing needs compiling."""
import numpy as np
from scipy import ndimage, stats
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import marching_cubes, mesh_surface_area

SEQ = ["FLAIR", "T1", "T1ce", "T2"]               # order matches the cache (flair, t1, t1ce, t2)
REG = ["ET", "TC", "WT"]

def region_masks(lbl):                              # lbl uses 0,1,2,3 (3 = ET) or 0,1,2,4
    l = lbl.copy(); l[l == 4] = 3
    return {"ET": l == 3, "TC": np.isin(l, [1, 3]), "WT": l > 0}

FO_NAMES = ["mean", "std", "p10", "p25", "median", "p75", "p90", "iqr", "skew", "kurt", "entropy", "energy", "mad", "range"]
def first_order(v):
    if v.size < 5: return [np.nan] * len(FO_NAMES)
    p10, p25, med, p75, p90 = np.percentile(v, [10, 25, 50, 75, 90])
    h, _ = np.histogram(v, bins=32); pr = h[h > 0] / h.sum()
    return [v.mean(), v.std(), p10, p25, med, p75, p90, p75 - p25, stats.skew(v), stats.kurtosis(v),
            -(pr * np.log2(pr)).sum(), (v ** 2).mean(), np.abs(v - v.mean()).mean(), p90 - p10]

GLCM_NAMES = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM", "entropy"]
def glcm(img, mask, levels=32, max_slices=12):
    vals = img[mask]
    if vals.size < 30: return [np.nan] * len(GLCM_NAMES)
    lo, hi = np.percentile(vals, [0.5, 99.5]); hi = hi if hi > lo else lo + 1e-3
    q = np.zeros(img.shape, np.uint8); q[mask] = (np.clip((img[mask] - lo) / (hi - lo), 0, 1) * (levels - 1)).astype(np.uint8) + 1
    areas = mask.sum((1, 2)); zs = np.argsort(areas)[::-1][:max_slices]; zs = [z for z in zs if areas[z] >= 10]
    acc = []
    for z in zs:
        P = graycomatrix(q[z], [1], [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=levels + 1, symmetric=True, normed=False)
        P = P[1:, 1:].astype(float)                 # drop background level
        s = P.sum((0, 1), keepdims=True); s[s == 0] = 1; P = P / s
        feats = [graycoprops(P, k).mean() for k in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]]
        ent = -(P * np.log2(P + 1e-12)).sum((0, 1)).mean()
        acc.append(feats + [ent])
    return list(np.nanmean(np.array(acc), 0)) if acc else [np.nan] * len(GLCM_NAMES)

SHAPE_NAMES = ["volume_cm3", "surface_cm2", "sphericity", "major_axis", "minor_axis", "least_axis", "elongation", "flatness"]
def shape(mask, spacing=(1, 1, 1)):
    n = mask.sum()
    if n < 10: return [0.0] + [np.nan] * (len(SHAPE_NAMES) - 1)
    vol = n * np.prod(spacing)
    try:
        verts, faces, _, _ = marching_cubes(np.pad(mask, 1).astype(np.uint8), 0.5, spacing=spacing)
        area = mesh_surface_area(verts, faces)
    except Exception: area = np.nan
    sph = (np.pi ** (1 / 3)) * (6 * vol) ** (2 / 3) / area if area and area > 0 else np.nan
    pts = np.argwhere(mask) * np.array(spacing); ev = np.sort(np.linalg.eigvalsh(np.cov(pts.T)))[::-1]; ev = np.clip(ev, 1e-9, None)
    major, minor, least = 4 * np.sqrt(ev)
    return [vol / 1000, area / 100, sph, major, minor, least, np.sqrt(ev[1] / ev[0]), np.sqrt(ev[2] / ev[0])]

def case_features(img_dchw, lbl_dhw, spacing=(1, 1, 1), log_sigmas=(1.0, 3.0)):
    """img: D,4,h,w (z-scored) ; lbl: D,h,w. Returns {feature_name: value}."""
    out = {}; R = region_masks(np.asarray(lbl_dhw))
    if R["WT"].sum() == 0:
        return out
    zz, yy, xx = np.where(R["WT"]); m = 8
    sl = (slice(max(zz.min() - m, 0), zz.max() + m + 1), slice(max(yy.min() - m, 0), yy.max() + m + 1), slice(max(xx.min() - m, 0), xx.max() + m + 1))
    R = {k: v[sl] for k, v in R.items()}
    for r in REG:
        for n, v in zip(SHAPE_NAMES, shape(R[r], spacing)): out[f"{r}_shape_{n}"] = v
    for si, s in enumerate(SEQ):
        vol = np.asarray(img_dchw[:, si], dtype=np.float32)[sl]
        filt = {"orig": vol, **{f"log{int(g)}": ndimage.gaussian_laplace(vol, g) for g in log_sigmas}}
        for r in REG:
            msk = R[r]
            for fname, fv in filt.items():
                for n, v in zip(FO_NAMES, first_order(fv[msk])): out[f"{s}_{r}_{fname}_{n}"] = v
            for n, v in zip(GLCM_NAMES, glcm(vol, msk)): out[f"{s}_{r}_glcm_{n}"] = v
    return out

def feature_region(name):
    if name.startswith(("age", "resection")): return "Clinical"
    for r in REG:
        if f"_{r}_" in name or name.startswith(f"{r}_"): return r
    return "Other"

def feature_space(name):
    for s in SEQ:
        for r in REG:
            if name.startswith(f"{s}_{r}_"): return f"{s}x{r}"
    return feature_region(name)
