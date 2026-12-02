"""RO3 - tri-level explainability: global SHAP, per-patient SHAP, LIME check, faithfulness, and spatial SHAP on the MRI."""
import numpy as np, pandas as pd, shap, matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from scipy.stats import spearmanr
from .radiomics import feature_region, region_masks
from .ro2 import CLASSES

REGION_COLORS = {"ET": "#C62828", "TC": "#EF8F00", "WT": "#1565C0", "Clinical": "#6A1B9A", "Other": "#757575"}
SHORT = 2

def shap_short(P, Z):
    """SHAP values (log-odds) for the SHORT-survival (high-risk) class of the XGBoost branch."""
    ex = shap.TreeExplainer(P["xgb"]); sv = ex.shap_values(Z)
    if isinstance(sv, list): sv = np.stack(sv, -1)
    sv = np.asarray(sv); base = np.ravel(ex.expected_value)
    return sv[:, :, SHORT], float(base[SHORT] if base.size > 1 else base[0])

def global_importance(P, Z, top=15, path=None):
    sv, _ = shap_short(P, Z); imp = np.abs(sv).mean(0); names = np.array(P["sel_names"])
    df = pd.DataFrame({"feature": names, "mean_abs_shap": imp, "region": [feature_region(n) for n in names]}).sort_values("mean_abs_shap", ascending=False)
    share = (df.groupby("region").mean_abs_shap.sum() / df.mean_abs_shap.sum()).sort_values(ascending=False)
    if path:
        d = df.head(top)[::-1]; fig, ax = plt.subplots(figsize=(8, 0.38 * len(d) + 1.2))
        ax.barh(d.feature, d.mean_abs_shap, color=[REGION_COLORS[r] for r in d.region])
        ax.set_xlabel("mean |SHAP| (SHORT-survival log-odds)"); ax.set_title(f"Top-{len(d)} features - global SHAP")
        for r, c in REGION_COLORS.items():
            if r in set(d.region): ax.bar(0, 0, color=c, label=r)
        ax.legend(loc="lower right", fontsize=8); plt.tight_layout(); plt.savefig(path, dpi=200); plt.close()
    return df, share, sv

def waterfalls(P, Z, sv, ids, idx_list, out_prefix):
    _, base = shap_short(P, Z[:1]); paths = []
    for i in idx_list:
        exp = shap.Explanation(values=sv[i], base_values=base, data=Z[i], feature_names=P["sel_names"])
        plt.figure(); shap.plots.waterfall(exp, max_display=8, show=False)
        plt.title(f"{ids[i]} - SHAP for SHORT survival", fontsize=10); plt.tight_layout()
        p = f"{out_prefix}_{ids[i]}.png"; plt.savefig(p, dpi=200, bbox_inches="tight"); plt.close(); paths.append(p)
    return paths

def lime_agreement(P, Ztr, Z, sv, n=30, num_features=10, seed=0):
    from lime.lime_tabular import LimeTabularExplainer
    ex = LimeTabularExplainer(Ztr, feature_names=P["sel_names"], class_names=CLASSES, discretize_continuous=True, random_state=seed)
    rng = np.random.default_rng(seed); idx = rng.choice(len(Z), size=min(n, len(Z)), replace=False)
    overlaps, rhos, rows = [], [], []
    for i in idx:
        e = ex.explain_instance(Z[i], P["xgb"].predict_proba, labels=[SHORT], num_features=num_features, num_samples=2000)
        w = np.zeros(Z.shape[1])
        for fi, wt in e.as_map()[SHORT]: w[fi] = wt
        s = sv[i]; top_s, top_l = set(np.argsort(-np.abs(s))[:3]), set(np.argsort(-np.abs(w))[:3])
        overlaps.append(len(top_s & top_l) / 3); rho = spearmanr(np.abs(s), np.abs(w)).correlation
        rhos.append(rho); rows.append({"patient_index": int(i), "top3_overlap": overlaps[-1], "spearman_abs": rho})
    return {"mean_top3_overlap": float(np.mean(overlaps)), "mean_spearman_abs": float(np.nanmean(rhos)), "n_patients": len(idx)}, pd.DataFrame(rows)

def region_scores(P, sv_row):
    names = P["sel_names"]; out = {"ET": 0.0, "TC": 0.0, "WT": 0.0, "Clinical": 0.0}
    for n, v in zip(names, sv_row):
        r = feature_region(n); out[r if r in out else "Clinical"] += float(v)
    return out

def spatial_overlay(img_dchw, lbl_dhw, phi, title, path, beta=0.55):
    """Paint region SHAP scores on the voxels (WT -> TC -> ET, inner region wins) and overlay on the T1ce slice."""
    brain = (np.asarray(img_dchw) != 0).any(1)
    R = {k: v & brain for k, v in region_masks(np.asarray(lbl_dhw)).items()}; H = np.zeros(R["WT"].shape, np.float32)
    for r in ("WT", "TC", "ET"): H[R[r]] = phi[r]
    m = max(abs(phi["ET"]), abs(phi["TC"]), abs(phi["WT"]), 1e-6); H = H / m
    key = "ET" if R["ET"].any() else ("TC" if R["TC"].any() else "WT")
    z = int(np.argmax(R[key].sum((1, 2)))); t1ce = np.asarray(img_dchw[z, 2], dtype=np.float32)
    fig, ax = plt.subplots(1, 3, figsize=(13, 4.6)); norm = TwoSlopeNorm(vmin=-1, vcenter=0, vmax=1)
    for a in ax: a.imshow(np.rot90(t1ce), cmap="gray"); a.axis("off")
    for r, c in (("WT", "#1565C0"), ("TC", "#EF8F00"), ("ET", "#C62828")):
        ax[0].contour(np.rot90(R[r][z]), levels=[0.5], colors=c, linewidths=1.2)
    ax[0].set_title("(a) T1ce + ET / TC / WT masks")
    Hz = np.ma.masked_where(~R["WT"][z], H[z])
    ax[1].imshow(np.rot90(Hz), cmap="coolwarm", norm=norm); ax[1].set_title("(b) Region-level SHAP map")
    im = ax[2].imshow(np.rot90(Hz), cmap="coolwarm", norm=norm, alpha=beta); ax[2].set_title("(c) Fused clinical overlay")
    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.01); cb.set_label("SHAP (normalised): - lower risk / + higher risk")
    fig.suptitle(f"{title}   ET {phi['ET']:+.3f} · TC {phi['TC']:+.3f} · WT {phi['WT']:+.3f} · clinical {phi['Clinical']:+.3f}", fontsize=10)
    plt.savefig(path, dpi=200, bbox_inches="tight"); plt.close(); return path
