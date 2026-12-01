"""Find BraTS data in Drive, preprocess once, cache cropped/normalised arrays on the Colab disk."""
import os, glob, json, numpy as np, nibabel as nib
from concurrent.futures import ThreadPoolExecutor
from .evalcore import find_cases, seg_file

MODS = ["flair", "t1", "t1ce", "t2"]

def find_data_root(start):
    """Folder that holds survival_info.csv / survival_data.csv (searches 3 levels down)."""
    for depth in range(4):
        for pat in ("survival_info.csv", "survival_data.csv", "name_mapping.csv"):
            hits = glob.glob(os.path.join(start, *(["*"] * depth), pat))
            if hits: return os.path.dirname(hits[0])
    return start

def mod_file(case_dir, m):
    return glob.glob(os.path.join(case_dir, f"*_{m}.nii*"))[0]

def _norm(v):
    """z-score inside the brain (non-zero voxels), clip to [-5, 5]; background stays 0."""
    v = v.astype(np.float32); m = v > 0
    if m.sum() > 100:
        mu, sd = v[m].mean(), v[m].std() + 1e-6
        v = np.where(m, np.clip((v - mu) / sd, -5, 5), 0)
    return v

def preprocess_case(cid, case_dir, cache_dir, crop):
    meta_f = os.path.join(cache_dir, f"{cid}.json")
    if os.path.exists(meta_f): return json.load(open(meta_f))
    nii = nib.load(mod_file(case_dir, "flair"))
    vols = np.stack([_norm(np.asarray(nib.load(mod_file(case_dir, m)).dataobj)) for m in MODS])  # 4,H,W,D
    seg = np.asarray(nib.load(seg_file(case_dir)).dataobj).astype(np.uint8)
    H, W, D = seg.shape
    brain = (vols != 0).any(0)
    xs, ys = np.where(brain.any(2))
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    x0 = int(np.clip(cx - crop // 2, 0, max(H - crop, 0))); y0 = int(np.clip(cy - crop // 2, 0, max(W - crop, 0)))
    v = vols[:, x0:x0 + crop, y0:y0 + crop, :]; s = seg[x0:x0 + crop, y0:y0 + crop, :]
    pad = ((0, 0), (0, crop - v.shape[1]), (0, crop - v.shape[2]), (0, 0))
    v = np.pad(v, pad); s = np.pad(s, pad[1:])
    s = s.copy(); s[s == 4] = 3                                   # train labels 0,1,2,3
    np.save(os.path.join(cache_dir, f"{cid}_img.npy"), np.ascontiguousarray(v.transpose(3, 0, 1, 2)).astype(np.float16))  # D,4,h,w
    np.save(os.path.join(cache_dir, f"{cid}_seg.npy"), np.ascontiguousarray(s.transpose(2, 0, 1)))                        # D,h,w
    tumor_z = np.where((s > 0).any((0, 1)))[0].tolist(); brain_z = np.where(brain.any((0, 1)))[0].tolist()
    meta = {"case": cid, "dir": case_dir, "shape": [H, W, D], "x0": x0, "y0": y0, "crop": crop,
            "zooms": [float(z) for z in nii.header.get_zooms()[:3]], "affine": nii.affine.tolist(),
            "tumor_z": tumor_z, "brain_z": brain_z}
    json.dump(meta, open(meta_f, "w")); return meta

def build_cache(data_root, cache_dir, crop=192, limit=None, workers=4):
    os.makedirs(cache_dir, exist_ok=True)
    cases = find_cases(data_root)
    items = list(cases.items())[:limit] if limit else list(cases.items())
    metas = {}
    try:
        from tqdm.auto import tqdm
    except Exception:
        tqdm = lambda x, **k: x
    with ThreadPoolExecutor(workers) as ex:
        futs = {ex.submit(preprocess_case, cid, d, cache_dir, crop): cid for cid, d in items}
        for f in tqdm(futs, total=len(futs), desc="Preprocessing"):
            m = f.result(); metas[m["case"]] = m
    return dict(sorted(metas.items()))

def load_cached(cache_dir, cid, mmap=True):
    mode = "r" if mmap else None
    return (np.load(os.path.join(cache_dir, f"{cid}_img.npy"), mmap_mode=mode),
            np.load(os.path.join(cache_dir, f"{cid}_seg.npy"), mmap_mode=mode))

def to_full_volume(pred_dhw, meta):
    """Cropped prediction (D,h,w, labels 0..3) -> full-size BraTS volume (H,W,D, labels 0,1,2,4)."""
    H, W, D = meta["shape"]; x0, y0, c = meta["x0"], meta["y0"], meta["crop"]
    full = np.zeros((H, W, D), np.uint8)
    p = pred_dhw.transpose(1, 2, 0)
    hh, ww = min(c, H - x0), min(c, W - y0)
    full[x0:x0 + hh, y0:y0 + ww, :] = p[:hh, :ww, :D]
    full[full == 3] = 4
    return full

def crop_like_cache(vol_hwd, meta):
    """Full-size (H,W,D) array -> cached frame (D,h,w)."""
    x0, y0, c = meta["x0"], meta["y0"], meta["crop"]
    v = vol_hwd[x0:x0 + c, y0:y0 + c, :]
    v = np.pad(v, ((0, c - v.shape[0]), (0, c - v.shape[1]), (0, 0)))
    return v.transpose(2, 0, 1)
