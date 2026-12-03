"""RO3 - tri-level segmentation-aware XAI for the RO2 fusion model (PPT slides 19-20, 29-33).
Level 1  segmentation : attention rollout on the CSA-Net ViT bottleneck            -> where did RO1 look?
Level 2  features     : SHAP (main) + LIME (cross-check) on the fused inputs [x_r, z, c] of the survival head
Level 3  spatial      : attention-gate maps x Grad-CAM (VGG16 block 5) on the MRI    -> where does the risk come from?
Checks               : SHAP-LIME agreement, deletion / insertion against a random baseline, C-index masking test,
                       attention-gate vs Grad-CAM correlation (rho), Grad-CAM mass inside the tumour mask.
Explained output     : R = 1 - S(365), the predicted 1-year death risk."""
import numpy as np, pandas as pd, torch, torch.nn.functional as F, matplotlib.pyplot as plt
from scipy.stats import spearmanr
from lifelines.utils import concordance_index
from .radiomics import feature_region
from . import ro2 as RO2
from .ro2_net import N_MRI, REGIONS

REGION_COLORS = {"ET": "#C62828", "TC": "#EF8F00", "WT": "#1565C0", "Clinical": "#6A1B9A", "Other": "#757575"}
T_EXPLAIN = 365.0

# ====================================================================== level 1: CSA-Net attention rollout
@torch.no_grad()
def attention_rollout(net, x):
    """x: 1,3,4,H,W (previous / centre / next slice). Rollout over the ViT layers (Abnar & Zuidema 2020);
    returns an H,W map in [0, 1] of how much attention each bottleneck position receives."""
    net.eval(); B, S, C, H, W = x.shape
    feats = net.enc(x.reshape(B * S, C, H, W)); f = [t.reshape(B, S, *t.shape[1:]) for t in feats]
    z = net.fuse(net.attend(f[3])); b, d, h, w = z.shape; t = z.flatten(2).transpose(1, 2)
    pos = net.pos if net.pos.shape[1] == h * w else F.interpolate(net.pos[:, :256].transpose(1, 2).reshape(1, d, 16, 16), size=(h, w),
                                                                   mode="bilinear", align_corners=False).flatten(2).transpose(1, 2)
    t = t + pos[:, :h * w]; A = torch.eye(h * w, device=x.device)[None]
    for layer in net.vit.layers:
        y = layer.norm1(t) if layer.norm_first else t
        _, a = layer.self_attn(y, y, y, need_weights=True, average_attn_weights=True)
        a = 0.5 * a + 0.5 * torch.eye(h * w, device=x.device)[None]; A = (a / a.sum(-1, keepdim=True)) @ A
        t = layer(t)
    m = A.mean(1).reshape(1, 1, h, w)
    m = F.interpolate(m, size=(H, W), mode="bilinear", align_corners=False)[0, 0]
    m = (m - m.min()) / (m.max() - m.min() + 1e-8)
    return m.cpu().numpy()

# ====================================================================== level 2: explanation space of the survival head
class HeadExplainer:
    """Explains R = 1 - S(365) of the fusion + survival head as a function of its inputs:
    each selected radiomic feature, the ET / TC / WT parts of the deep vector z (one group each), age and resection.
    Deep groups and resection are stored as row ids / codes so SHAP and LIME can swap them with background patients."""
    def __init__(self, model, bundle, device="cuda"):
        self.m, self.b, self.dev = model.eval(), bundle, device
        self.prep, bank = bundle["prep"], bundle["bank"]
        self.use = model.use; self.edges = self.prep.edges
        self.groups = model.deep.group_slices() if model.deep is not None else {}
        self.names, self.kind = [], []
        if self.use["rad"]: self.names += list(self.prep.sel_names); self.kind += ["rad"] * len(self.prep.sel_names)
        if self.use["deep"]: self.names += [f"{r} deep features" for r in REGIONS]; self.kind += [f"deep_{r}" for r in REGIONS]
        if self.use["clin"]: self.names += ["Age", "Resection"]; self.kind += ["age", "res"]
        self.zbank = []; self.bg = self.rows(bank["xr"], bank["z"], bank["c"])

    def rows(self, xr, z, c):
        """Patients -> explanation rows (n, n_features)."""
        n = len(c); cols = []
        if self.use["rad"]: cols.append(xr)
        if self.use["deep"]:
            ids = np.arange(len(self.zbank), len(self.zbank) + n); self.zbank += list(z)
            cols.append(np.repeat(ids[:, None], 3, 1).astype(float))
        if self.use["clin"]: cols.append(np.column_stack([c[:, 0], c[:, 1:4].argmax(1)]))
        return np.column_stack(cols).astype(float)

    def _inputs(self, M):
        i = 0; xr = z = c = None; t = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=self.dev)
        if self.use["rad"]: k = len(self.prep.sel_names); xr = t(M[:, :k]); i = k
        if self.use["deep"]:
            Zb = np.asarray(self.zbank); ids = np.rint(M[:, i:i + 3]).astype(int); zz = np.zeros((len(M), Zb.shape[1]), np.float32)
            for g, r in enumerate(REGIONS): sl = self.groups[r]; zz[:, sl] = Zb[ids[:, g]][:, sl]
            z = t(zz); i += 3
        if self.use["clin"]:
            code = np.clip(np.rint(M[:, i + 1]).astype(int), 0, 2); cc = np.zeros((len(M), 4), np.float32); cc[:, 0] = M[:, i]; cc[np.arange(len(M)), 1 + code] = 1
            c = t(cc)
        return xr, z, c

    @torch.no_grad()
    def f(self, M, batch=4096):
        """R = 1 - S(365) for explanation rows M."""
        M = np.atleast_2d(M); out = []
        for s in range(0, len(M), batch):
            xr, z, c = self._inputs(M[s:s + batch]); h, _ = self.m.fuse_head(xr, z, c)
            out.append(1 - RO2.S_at(RO2.survival(h.float().cpu().numpy()), self.edges, T_EXPLAIN))
        return np.concatenate(out)

    def region_of(self, j):
        k = self.kind[j]
        if k == "rad": return feature_region(self.names[j])
        if k.startswith("deep_"): return k[5:]
        return "Clinical"

def shap_values(ex, M, nsamples=1000, n_bg=30, seed=0):
    import shap
    rng = np.random.default_rng(seed); bg = ex.bg[rng.choice(len(ex.bg), size=min(n_bg, len(ex.bg)), replace=False)]
    k = shap.KernelExplainer(ex.f, bg)
    sv = np.asarray(k.shap_values(M, nsamples=nsamples, silent=True)).reshape(len(M), -1)
    return sv, float(np.ravel(k.expected_value)[0])

def lime_values(ex, M, n_samples=1000, seed=0):
    """LIME (Ribeiro et al. 2016) on the same features: on/off perturbations (off = value of a random background
    patient), exponential kernel, weighted ridge surrogate via lime.lime_base.LimeBase."""
    from lime.lime_base import LimeBase
    rng = np.random.default_rng(seed); p = M.shape[1]; width = 0.75 * np.sqrt(p)
    base = LimeBase(lambda d: np.sqrt(np.exp(-(d ** 2) / width ** 2)), random_state=seed); W = np.zeros_like(M)
    for i, x in enumerate(M):
        on = rng.random((n_samples, p)) < 0.5; on[0] = True
        bg = ex.bg[rng.integers(0, len(ex.bg), n_samples)]; X = np.where(on, x[None], bg)
        y = ex.f(X)[:, None]; dist = np.sqrt((~on).sum(1))
        _, expl, _, _ = base.explain_instance_with_data(on.astype(float), y, dist, 0, p, feature_selection="none")
        for j, w in expl: W[i, j] = w
    return W

def agreement(SV, LV, ks=(3, 10, 20)):
    rows = []
    for s, l in zip(SV, LV):
        r = {"spearman_r": spearmanr(np.abs(s), np.abs(l)).correlation}
        for k in ks:
            k2 = min(k, len(s)); r[f"top{k}_overlap"] = len(set(np.argsort(-np.abs(s))[:k2]) & set(np.argsort(-np.abs(l))[:k2])) / k2
        top = np.argsort(-np.abs(s))[:min(10, len(s))]; r["sign_agreement"] = float((np.sign(s[top]) == np.sign(l[top])).mean())
        rows.append(r)
    return pd.DataFrame(rows)

def region_scores(ex, sv_row):
    out = {"ET": 0.0, "TC": 0.0, "WT": 0.0, "Clinical": 0.0}
    for j, v in enumerate(sv_row):
        r = ex.region_of(j); out[r if r in out else "Clinical"] += float(v)
    return out

def feature_deletion_insertion(ex, M, rankings, n_bg=20, seed=0):
    """Remove (deletion) or reveal (insertion) features in ranked order. Removed features take background-patient values
    (averaged over n_bg patients). Curve = |R_k - R_ref| / |R_full - R_ref|; deletion AUC lower = better, insertion higher."""
    rng = np.random.default_rng(seed); bg = ex.bg[rng.choice(len(ex.bg), size=min(n_bg, len(ex.bg)), replace=False)]
    p = M.shape[1]; out = {k: {"deletion": [], "insertion": []} for k in rankings}
    for i, x in enumerate(M):
        def R(keep):                              # keep: boolean (p,) -> mean over background of R
            return ex.f(np.where(keep[None], x[None], bg)).mean()
        r_full, r_ref = R(np.ones(p, bool)), R(np.zeros(p, bool)); den = abs(r_full - r_ref)
        if den < 1e-3: continue
        for name, rank in rankings.items():
            order = rank[i]; dl, ins = [], []
            for k in range(p + 1):
                keep = np.ones(p, bool); keep[order[:k]] = False; dl.append(abs(R(keep) - r_ref) / den)
                keep = np.zeros(p, bool); keep[order[:k]] = True; ins.append(abs(R(keep) - r_ref) / den)
            out[name]["deletion"].append(np.mean(dl)); out[name]["insertion"].append(np.mean(ins))
    return pd.DataFrame({n: {"deletion_AUC": np.mean(v["deletion"]), "insertion_AUC": np.mean(v["insertion"]), "n": len(v["deletion"])}
                         for n, v in out.items()}).T

# ====================================================================== level 3: attention gates x Grad-CAM
def _R_torch(h, edges, t=T_EXPLAIN):
    S = torch.cumprod(1 - h.float(), 1); xs = np.concatenate([[0.0], edges])
    k = int(np.searchsorted(xs, t, side="right"))
    if k >= len(xs): return 1 - S[:, -1]
    s_prev = torch.ones_like(S[:, 0]) if k == 1 else S[:, k - 2]; s_next = S[:, k - 1]
    return 1 - (s_prev + (t - xs[k - 1]) / (xs[k] - xs[k - 1]) * (s_next - s_prev))

def spatial_maps(model, bundle, img, xr, c, device="cuda"):
    """img: S,7,H,W (one patient). Returns Grad-CAM G, attention-gate map gamma = up(g3)*up(g4), fused H = norm(gamma*G) in WT."""
    model.eval(); prep = bundle["prep"]
    x = torch.as_tensor(np.asarray(img, np.float32), device=device)[None]
    xr_t = torch.as_tensor(prep.rad(xr[None]) if xr is not None else np.zeros((1, 0), np.float32), device=device)
    c_t = torch.as_tensor(prep.clin(c[None]), device=device)
    with torch.enable_grad():
        h, ex = model(x, xr_t, c_t, keep=True); R = _R_torch(h, prep.edges)
        g5 = ex["g5"]; grad = torch.autograd.grad(R.sum(), g5)[0]
    H, W = x.shape[-2:]; up = lambda a: F.interpolate(a, size=(H, W), mode="bilinear", align_corners=False)[:, 0]
    G = F.relu((grad.mean((2, 3), keepdim=True) * g5).sum(1, keepdim=True)); G = up(G).detach()
    G = (G / (G.max() + 1e-8)).cpu().numpy()
    if ex["gamma3"] is not None: gam = (up(ex["gamma3"]) * up(ex["gamma4"])).detach().cpu().numpy()
    else: gam = np.ones_like(G)
    wt = np.asarray(img[:, 6], dtype=np.float32) > 0.5
    Hm = gam * G; Hm = np.where(wt, Hm / (Hm[wt].max() + 1e-8) if wt.any() else Hm, 0)
    ok = wt.sum() > 10 and np.std(G[wt]) > 0 and np.std(gam[wt]) > 0
    rho = spearmanr(gam[wt], G[wt]).correlation if ok else np.nan
    mass_in = float(G[wt].sum() / G.sum()) if G.sum() > 0 else np.nan        # nan: Grad-CAM all zero for this patient
    return dict(G=G, gamma=gam, H=Hm, R=float(R.item()), rho=rho, gradcam_mass_in_WT=mass_in, slice_w=ex["slice_w"].detach().cpu().numpy()[0])

def _mask_mri(img, vox):
    x = np.array(img, dtype=np.float32, copy=True); x[:, :N_MRI][np.broadcast_to(vox[:, None], x[:, :N_MRI].shape)] = 0; return x

def _order(score, wt):
    idx = np.flatnonzero(wt.ravel()); return idx[np.argsort(-score.ravel()[idx], kind="stable")]

def masked_inputs(img, H, frac, mode, rng):
    """Set the MRI channels to 0 on a fraction of the WT voxels: top / bottom of H, or random."""
    wt = np.asarray(img[:, 6]) > 0.5; idx = _order(H, wt) if mode != "random" else rng.permutation(np.flatnonzero(wt.ravel()))
    n = int(round(frac * len(idx))); pick = idx[:n] if mode in ("top", "random") else idx[::-1][:n]
    vox = np.zeros(wt.size, bool); vox[pick] = True
    return _mask_mri(img, vox.reshape(wt.shape))

def cindex_masking_test(model, bundle, D, idx, maps, device="cuda", seed=0):
    """C-index of the test patients after masking the top 10 / 20 / 30 %, bottom 20 % or a random 20 % of H inside WT."""
    rng = np.random.default_rng(seed); prep = bundle["prep"]; T, E = D["T"][idx], D["E"][idx]; rows = []
    conds = [("No masking (baseline)", None, 0), ("Top-10% heatmap masked", "top", .1), ("Top-20% heatmap masked", "top", .2),
             ("Top-30% heatmap masked", "top", .3), ("Bottom-20% heatmap masked", "bottom", .2), ("Random 20% masked (control)", "random", .2)]
    Ds = RO2.subset(D, np.asarray(idx)); loc = np.arange(len(idx))
    for name, mode, frac in conds:
        Dm = dict(Ds)
        if mode: Dm["IMG"] = np.stack([masked_inputs(Ds["IMG"][j], maps[i], frac, mode, rng) for j, i in enumerate(idx)]).astype(np.float16)
        R = RO2.predict(model, prep, Dm, loc, device)
        rows.append({"condition": name, "C_index": concordance_index(T, R["pred_days"], E)})
    df = pd.DataFrame(rows); df["delta_C_index"] = df.C_index - df.C_index.iloc[0]
    return df

@torch.no_grad()
def _R_images(model, prep, imgs, xr, c, device, batch=8):
    out = []
    xr_t = torch.as_tensor(prep.rad(xr[None]) if xr is not None else np.zeros((1, 0), np.float32), device=device)
    c_t = torch.as_tensor(prep.clin(c[None]), device=device)
    for s in range(0, len(imgs), batch):
        x = torch.as_tensor(np.stack(imgs[s:s + batch]), device=device); n = len(x)
        h, _ = model(x, xr_t.expand(n, -1), c_t.expand(n, -1)); out.append(_R_torch(h, prep.edges).cpu().numpy())
    return np.concatenate(out)

def spatial_deletion_insertion(model, bundle, img, xr, c, maps, steps=10, device="cuda", seed=0):
    """Deletion / insertion curves on the MRI for each spatial map (e.g. Grad-CAM, attention gate, fused H, random)."""
    rng = np.random.default_rng(seed); prep = bundle["prep"]; wt = np.asarray(img[:, 6]) > 0.5
    idx_all = np.flatnonzero(wt.ravel()); fr = np.linspace(0, 1, steps + 1); res = {}
    full = np.zeros(wt.size, bool); full[idx_all] = True; ref_img = _mask_mri(img, full.reshape(wt.shape))
    r_full, r_ref = _R_images(model, prep, [np.asarray(img, np.float32), ref_img], xr, c, device)
    den = abs(r_full - r_ref)
    if den < 1e-3 or not len(idx_all): return None
    for name, mp in maps.items():
        order = rng.permutation(idx_all) if mp is None else _order(mp, wt); imgs = []
        for q in fr:
            v = np.zeros(wt.size, bool); v[order[:int(round(q * len(order)))]] = True; imgs.append(_mask_mri(img, v.reshape(wt.shape)))
        for q in fr:
            v = full.copy(); v[order[:int(round(q * len(order)))]] = False; imgs.append(_mask_mri(img, v.reshape(wt.shape)))
        r = np.abs(_R_images(model, prep, imgs, xr, c, device) - r_ref) / den
        res[name] = {"deletion_AUC": float(r[:len(fr)].mean()), "insertion_AUC": float(r[len(fr):].mean())}
    return res

# ====================================================================== helpers to line up RO1 outputs with the VGG16 input
def display_slice(img):
    """Slice of the 8-slice input with the largest WT area (used for all figures)."""
    return int(np.argmax(np.asarray(img[:, 6]).sum((1, 2))))

def crop_to_deep(lbl_dhw, info, size=128):
    """Cached-frame label volume (D,h,w) -> WT masks on the VGG16 input slices / window (S,size,size)."""
    out = np.zeros((len(info["z"]), size, size), bool)
    for i, z in enumerate(info["z"]):
        w = np.asarray(lbl_dhw[z])[info["y0"]:info["y0"] + size, info["x0"]:info["x0"] + size] > 0; out[i, :w.shape[0], :w.shape[1]] = w
    return out

def rollout_on_deep_slice(nets, img_cache, info, s, size=128, device="cuda"):
    """CSA-Net attention rollout (mean over the given fold models) on input slice s, cut to the VGG16 window."""
    from .ro1 import stack_slices
    x = torch.as_tensor(stack_slices(img_cache, info["z"][s])[None], device=device)
    m = np.mean([attention_rollout(n, x) for n in nets], 0); out = np.zeros((size, size), np.float32)
    w = m[info["y0"]:info["y0"] + size, info["x0"]:info["x0"] + size]; out[:w.shape[0], :w.shape[1]] = w
    return out

# ====================================================================== figures
def global_importance(ex, SV, top=15, path=None):
    imp = np.abs(SV).mean(0); df = pd.DataFrame({"feature": ex.names, "mean_abs_shap": imp, "region": [ex.region_of(j) for j in range(len(imp))]})
    df = df.sort_values("mean_abs_shap", ascending=False); share = (df.groupby("region").mean_abs_shap.sum() / df.mean_abs_shap.sum()).sort_values(ascending=False)
    if path:
        d = df.head(top)[::-1]; fig, ax = plt.subplots(figsize=(8, 0.38 * len(d) + 1.2))
        ax.barh(d.feature, d.mean_abs_shap, color=[REGION_COLORS.get(r, "#757575") for r in d.region])
        for r, col in REGION_COLORS.items():
            if r in set(d.region): ax.bar(0, 0, color=col, label=r)
        ax.set_xlabel("mean |SHAP| on 1-year death risk R"); ax.set_title(f"Global feature importance (top {len(d)})"); ax.legend(fontsize=8, loc="lower right")
        plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()
    return df, share

def beeswarm(ex, SV, M, path, top=15):
    import shap
    data = M.copy().astype(float); data[:, [j for j, k in enumerate(ex.kind) if k.startswith("deep_")]] = np.nan
    plt.figure(); shap.plots.beeswarm(shap.Explanation(values=SV, data=data, feature_names=ex.names), max_display=top, show=False)
    plt.title("SHAP summary - 1-year death risk R"); plt.tight_layout(); plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close()

def shap_lime_figure(ex, sv, lv, base, title, path, top=10):
    """Left: SHAP waterfall; right: LIME weights for the same patient and features."""
    import shap
    fig = plt.figure(figsize=(14, 4.8)); ax1 = fig.add_subplot(1, 2, 1); plt.sca(ax1)
    shap.plots.waterfall(shap.Explanation(values=sv, base_values=base, feature_names=ex.names), max_display=top, show=False)
    ax1.set_title("SHAP waterfall (R = 1 - S(365))", fontsize=10)
    ax2 = fig.add_subplot(1, 2, 2); o = np.argsort(-np.abs(sv))[:top][::-1]
    ax2.barh([ex.names[j] for j in o], lv[o], color=["#C62828" if v > 0 else "#1565C0" for v in lv[o]])
    ax2.axvline(0, c="k", lw=.8); ax2.set_title("LIME weights, same features", fontsize=10)
    fig.suptitle(title, fontsize=11); plt.tight_layout(); plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close()

def spatial_figure(img, maps, title, path, gt_wt=None, rollout=None, beta=0.55):
    """(a) T1ce + ET/TC/WT, (b) CSA-Net attention rollout, (c) attention gate, (d) Grad-CAM, (e) fused overlay, (f) error map."""
    s = display_slice(img)
    t1ce = np.asarray(img[s, 2], dtype=np.float32); t1n = (t1ce - t1ce.min()) / (np.ptp(t1ce) + 1e-8)
    panels = [("(a) T1ce + ET / TC / WT", None)]
    if rollout is not None: panels.append(("(b) CSA-Net attention rollout", rollout))
    panels += [("(c) Attention-gate map", maps["gamma"][s]), ("(d) Grad-CAM (block 5)", maps["G"][s]), ("(e) Fused overlay", maps["H"][s])]
    if gt_wt is not None: panels.append(("(f) Error map (WT)", None))
    fig, ax = plt.subplots(1, len(panels), figsize=(3.3 * len(panels), 3.6))
    for a, (name, m) in zip(ax, panels):
        a.imshow(t1n, cmap="gray"); a.axis("off"); a.set_title(name, fontsize=9)
        if name.startswith("(a)"):
            for ch, col in ((6, "#1565C0"), (5, "#EF8F00"), (4, "#C62828")): a.contour(np.asarray(img[s, ch], float), levels=[.5], colors=col, linewidths=1)
        elif name.startswith("(e)"):
            a.imshow(np.clip(m, 0, 1), cmap="jet", alpha=beta * (m > 0.05))
        elif name.startswith("(f)"):
            p, g = np.asarray(img[s, 6]) > .5, np.asarray(gt_wt[s]) > .5; e = np.zeros(p.shape + (4,)); e[p & ~g] = (1, 0, 0, .7); e[g & ~p] = (0, .4, 1, .7)
            a.imshow(e); a.set_title("(f) Error map: red FP, blue FN", fontsize=9)
        else:
            a.imshow(m, cmap="jet", alpha=0.5)
    fig.suptitle(title, fontsize=10); plt.tight_layout(); plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close()
    return s
