"""RO2 - survival prediction from CSA-Net masks: 12-space radiomics (LASSO -> SHAP, 42 features) + attention-gated
VGG16 deep branch + clinical data (age, extent of resection), branch-weighted fusion and a discrete-time survival head.
Everything that learns from data (imputation, scaling, feature selection, interval cut points, network weights,
early stopping) is fitted inside the training folds only."""
import os, copy, time, numpy as np, pandas as pd, torch, torch.nn.functional as F, warnings
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import lasso_path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, confusion_matrix
from lifelines.utils import concordance_index
from .ro2_net import FusionSurvivalNet, N_MRI
warnings.filterwarnings("ignore", category=FutureWarning); warnings.filterwarnings("ignore", category=UserWarning)

CLASSES = ["LONG", "MEDIUM", "SHORT"]                    # index = risk order 0, 1, 2
SHORT_DAYS, LONG_DAYS = 304.2, 456.3                    # BraTS: < 10 months, 10-15 months, > 15 months (slides: 300 / 450 d)
def os_class_idx(d): return np.where(np.asarray(d) < SHORT_DAYS, 2, np.where(np.asarray(d) <= LONG_DAYS, 1, 0))

DEFAULT_CFG = dict(k=42, stage1_n=150, K=10, d=64, n_slices=8, size=128, backbone="vgg16_bn", pretrained=True,
                   use_rad=True, use_deep=True, use_clin=True, gates=True, gate_mask=True, dropout=0.5,
                   lr=1e-4, weight_decay=1e-4, epochs=100, patience=15, min_epochs=10, batch=8, val_frac=0.15)
VARIANTS = {"Radiomics only (no VGG16)": dict(use_deep=False), "VGG16 only (no radiomics)": dict(use_rad=False),
            "No attention gates": dict(gates=False), "Gates without the mask": dict(gate_mask=False),
            "Without age and resection": dict(use_clin=False), "ResNet50 deep branch": dict(backbone="resnet50"),
            "DenseNet121 deep branch": dict(backbone="densenet121")}

# ====================================================================== inputs for the deep branch
def build_deep_input(img_dchw, lbl_dhw, n_slices=8, size=128):
    """img: D,4,h,w (cached, z-scored) ; lbl: D,h,w (0,1,2,3 or 4 = ET). Returns S,7,size,size float16:
    4 MRI + ET / TC / WT masks on n_slices slices spread evenly over the tumour, crop centred on the tumour."""
    lbl = np.asarray(lbl_dhw).copy(); lbl[lbl == 4] = 3; img = np.asarray(img_dchw)
    wt = lbl > 0; D, _, h, w = img.shape
    if wt.sum() < 20:                                    # no tumour found: centre of the brain
        zs_t = np.where((img != 0).any((1, 2, 3)))[0]; z0, z1 = (zs_t.min(), zs_t.max()) if len(zs_t) else (0, D - 1)
        cy, cx = h // 2, w // 2
    else:
        zz, yy, xx = np.where(wt); z0, z1 = zz.min(), zz.max(); cy, cx = int(yy.mean()), int(xx.mean())
    zsel = np.round(np.linspace(z0, z1, n_slices)).astype(int)
    y0 = int(np.clip(cy - size // 2, 0, max(h - size, 0))); x0 = int(np.clip(cx - size // 2, 0, max(w - size, 0)))
    out = np.zeros((n_slices, N_MRI + 3, size, size), np.float16)
    for i, z in enumerate(zsel):
        sl = (slice(y0, y0 + size), slice(x0, x0 + size)); l = lbl[z][sl]; hh, ww = l.shape
        out[i, :N_MRI, :hh, :ww] = img[z][(slice(None),) + sl]
        out[i, 4, :hh, :ww] = l == 3; out[i, 5, :hh, :ww] = np.isin(l, [1, 3]); out[i, 6, :hh, :ww] = l > 0
    return out, dict(z=zsel.tolist(), y0=y0, x0=x0)

# ====================================================================== tabular inputs
def clinical_raw(df):
    """age + extent of resection one-hot (GTR / STR / NA = unknown or biopsy)."""
    res = df.get("ResectionStatus", pd.Series(["NA"] * len(df), index=df.index)).fillna("NA").astype(str).values
    return np.column_stack([df["Age"].astype(float).values] + [(res == v).astype(float) for v in ("GTR", "STR", "NA")])

def make_dataset(df, rad_cols, deep_dir=None, n_slices=8, size=128):
    """df: one row per patient with case, OS_days, event, Age, ResectionStatus and the radiomic columns."""
    D = dict(case=df.case.values, Xrad=df.reindex(columns=list(rad_cols)).to_numpy(float), rad_names=list(rad_cols), C=clinical_raw(df),
             T=df.OS_days.to_numpy(float), E=df.event.to_numpy(float), IMG=None)
    if deep_dir is not None:
        D["IMG"] = np.stack([np.load(os.path.join(deep_dir, f"{c}.npy")) for c in D["case"]])
    return D

def subset(D, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) else v) for k, v in D.items()}

# ====================================================================== radiomic selection (inside the fold)
def stage1_lasso(X, y_log, n_keep=150):
    alphas, coefs, _ = lasso_path(X, y_log, n_alphas=100, max_iter=5000)
    nz = (np.abs(coefs) > 0).sum(0)
    i = int(np.argmax(nz >= n_keep)) if (nz >= n_keep).any() else len(nz) - 1
    c = np.abs(coefs[:, i]); idx = np.where(c > 0)[0]
    if len(idx) > n_keep: idx = idx[np.argsort(c[idx])[::-1][:n_keep]]
    return np.sort(idx) if len(idx) else np.arange(X.shape[1])

def stage2_shap(X, y, k, seed):
    import shap
    rf = RandomForestClassifier(300, min_samples_leaf=3, n_jobs=-1, random_state=seed).fit(X, y)
    sv = shap.TreeExplainer(rf).shap_values(X)
    sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)
    imp = np.abs(sv).mean(axis=tuple(i for i in range(sv.ndim) if i != 1))
    return np.argsort(imp)[::-1][:min(k, X.shape[1])]

class Prep:
    """Imputer, scaler and LASSO -> SHAP selection for radiomics; age standardisation; interval cut points."""
    def fit(self, D, cfg, seed=0):
        X, T, E = D["Xrad"], D["T"], D["E"]
        self.imp = SimpleImputer(strategy="median").fit(X); self.sc = StandardScaler().fit(self.imp.transform(X))
        Z = np.nan_to_num(self.sc.transform(self.imp.transform(X)))
        dead = E == 1
        if cfg["use_rad"]:
            s1 = stage1_lasso(Z[dead], np.log(T[dead]), cfg["stage1_n"])
            self.sel = s1[stage2_shap(Z[dead][:, s1], os_class_idx(T[dead]), cfg["k"], seed)]; self.n_stage1 = len(s1)
        else:
            self.sel, self.n_stage1 = np.array([], int), 0
        self.sel_names = [D["rad_names"][i] for i in self.sel]
        self.age_mu, self.age_sd = float(np.nanmean(D["C"][:, 0])), float(np.nanstd(D["C"][:, 0]) + 1e-6)
        q = np.quantile(T[dead], np.arange(1, cfg["K"]) / cfg["K"])
        self.cuts = np.unique(np.round(q, 1)); self.K = len(self.cuts) + 1
        self.edges = np.append(self.cuts, max(T[dead].max(), self.cuts[-1] + 1))      # right end of each interval
        return self

    def rad(self, X):
        return np.nan_to_num(self.sc.transform(self.imp.transform(X)))[:, self.sel].astype(np.float32)

    def clin(self, C):
        c = C.astype(np.float32).copy(); c[:, 0] = np.nan_to_num((c[:, 0] - self.age_mu) / self.age_sd); return c

    def interval(self, T): return np.searchsorted(self.cuts, T, side="right")

# ====================================================================== discrete-time survival
def dt_nll(h, j, e, eps=1e-6):
    """L = -sum_i [ sum_{j<j_i} log(1-h_ij) + d_i log h_ij_i + (1-d_i) log(1-h_ij_i) ]   (mean over patients)."""
    h = h.clamp(eps, 1 - eps); K = h.shape[1]
    before = (torch.arange(K, device=h.device)[None] < j[:, None]).float()
    hj = h.gather(1, j[:, None]).squeeze(1)
    ll = (before * torch.log(1 - h)).sum(1) + e * torch.log(hj) + (1 - e) * torch.log(1 - hj)
    return -ll.mean()

def survival(h):                                          # S(t_k) = prod_{j<=k} (1 - h_j)
    return np.cumprod(1 - np.asarray(h, dtype=np.float64), axis=1)

def S_at(S, edges, t):
    """S(t) by linear interpolation between the interval ends (S(0) = 1); constant after the last end."""
    xs = np.concatenate([[0.0], edges]); return np.array([np.interp(t, xs, np.concatenate([[1.0], s])) for s in S])

def median_days(S, edges, cap=3.0):
    """Predicted OS = day where S(t) = 0.5 (linear interpolation). If S stays above 0.5, the last interval's hazard is
    extended beyond the last interval end (capped at cap x that end) so long survivors are still ranked, not tied."""
    xs = np.concatenate([[0.0], edges]); out = []
    for s in S:
        ys = np.concatenate([[1.0], s]); k = np.where(ys <= 0.5)[0]
        if not len(k):
            h_last = 1 - ys[-1] / max(ys[-2], 1e-9); L = xs[-1] - xs[-2]
            extra = L * np.log(0.5 / ys[-1]) / np.log(1 - h_last) if 0 < h_last < 1 else np.inf
            out.append(min(xs[-1] + extra, cap * xs[-1])); continue
        k = k[0]; out.append(xs[k - 1] + (ys[k - 1] - 0.5) / max(ys[k - 1] - ys[k], 1e-9) * (xs[k] - xs[k - 1]))
    return np.array(out)

# ====================================================================== training
def augment(x, gen):
    """Same random flip / rotation (+-15 deg) / intensity change for all slices of a patient. x: B,S,7,H,W."""
    B, S, C, H, W = x.shape; dev = x.device
    r = lambda *s: torch.rand(*s, generator=gen).to(dev)
    fl = r(B) < 0.5; x = torch.where(fl[:, None, None, None, None], x.flip(-1), x)
    fl = r(B) < 0.5; x = torch.where(fl[:, None, None, None, None], x.flip(-2), x)
    ang = (r(B) * 30 - 15) * np.pi / 180
    th = torch.zeros(B, 2, 3, device=dev); th[:, 0, 0] = th[:, 1, 1] = torch.cos(ang); th[:, 0, 1] = -torch.sin(ang); th[:, 1, 0] = torch.sin(ang)
    th = th.repeat_interleave(S, 0); xs = x.flatten(0, 1)
    xs = F.grid_sample(xs, F.affine_grid(th, xs.shape, align_corners=False), align_corners=False).view(B, S, C, H, W)
    scale, shift = (0.9 + 0.2 * r(B))[:, None, None, None, None], (0.2 * r(B) - 0.1)[:, None, None, None, None]
    mri = xs[:, :, :N_MRI]; mri = torch.where(mri != 0, mri * scale + shift, mri)
    return torch.cat([mri, xs[:, :, N_MRI:]], 2)

def build_model(cfg, n_rad):
    return FusionSurvivalNet(n_rad=n_rad, n_clin=4, K=cfg["K_eff"], d=cfg["d"], use_rad=cfg["use_rad"], use_deep=cfg["use_deep"],
                             use_clin=cfg["use_clin"], backbone=cfg["backbone"], pretrained=cfg["pretrained"], gates=cfg["gates"],
                             gate_mask=cfg["gate_mask"], dropout=cfg["dropout"])

def _tensors(D, prep, idx, device, with_img=True):
    t = lambda a: torch.as_tensor(a, device=device)
    xr = t(prep.rad(D["Xrad"][idx])); c = t(prep.clin(D["C"][idx]))
    img = t(np.asarray(D["IMG"][idx], dtype=np.float32)) if (with_img and D.get("IMG") is not None) else None
    return img, xr, c

def forward(model, D, prep, idx, device, batch=8, keep=False, grad=False):
    """Hazards (and z, beta) for patients idx."""
    model.eval(); H, Z, B = [], [], []
    ctx = torch.enable_grad() if grad else torch.no_grad()
    with ctx:
        for s in range(0, len(idx), batch):
            b = idx[s:s + batch]; img, xr, c = _tensors(D, prep, b, device, model.deep is not None)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                h, ex = model(img, xr, c, keep)
            H.append(h.float().cpu().numpy()); B.append(ex["beta"].float().cpu().numpy())
            if ex["z"] is not None: Z.append(ex["z"].float().cpu().numpy())
    return np.concatenate(H), (np.concatenate(Z) if Z else None), np.concatenate(B)

def train_model(D, tr, cfg, device="cuda", seed=0, log=print):
    """Fit Prep on the training patients, then the network with early stopping on an inner validation split."""
    cfg = {**DEFAULT_CFG, **cfg}; torch.manual_seed(seed); np.random.seed(seed)
    prep = Prep().fit(subset(D, tr), cfg, seed); cfg["K_eff"] = prep.K
    strat = os_class_idx(D["T"][tr]) * 2 + D["E"][tr].astype(int)
    if np.bincount(strat).min() < 2: strat = None
    itr, iva = train_test_split(tr, test_size=cfg["val_frac"], stratify=strat, random_state=seed)
    model = build_model(cfg, len(prep.sel)).to(device)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=(device == "cuda")); gen = torch.Generator().manual_seed(seed)
    j_all, e_all = prep.interval(D["T"]), D["E"]
    def val_loss():
        h, _, _ = forward(model, D, prep, iva, device, cfg["batch"])
        return dt_nll(torch.tensor(h), torch.tensor(j_all[iva]), torch.tensor(e_all[iva], dtype=torch.float32)).item()
    best, best_state, best_ep, hist = np.inf, None, 0, []
    for ep in range(cfg["epochs"]):
        model.train(); perm = itr[torch.randperm(len(itr), generator=gen).numpy()]; tot = 0.0
        for s in range(0, len(perm), cfg["batch"]):
            b = perm[s:s + cfg["batch"]]
            if len(b) < 2: continue
            img, xr, c = _tensors(D, prep, b, device, model.deep is not None)
            if img is not None: img = augment(img, gen)
            j = torch.as_tensor(j_all[b], device=device); e = torch.as_tensor(e_all[b], dtype=torch.float32, device=device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(device == "cuda")):
                h, _ = model(img, xr, c)
            loss = dt_nll(h.float(), j, e)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item() * len(b)
        vl = val_loss(); hist.append((tot / len(itr), vl))
        if vl < best - 1e-4: best, best_ep, best_state = vl, ep + 1, copy.deepcopy(model.state_dict())
        elif ep + 1 >= cfg["min_epochs"] and ep + 1 - best_ep >= cfg["patience"]: break
    model.load_state_dict(best_state); model.best_epoch, model.history = best_ep, hist
    log(f"    trained {len(hist)} epochs (best {best_ep}, val NLL {best:.3f})")
    return model, prep, cfg

def make_bundle(model, prep, cfg, D, tr, device, bank_n=60, seed=0):
    """Everything needed to apply the model elsewhere (incl. a background bank of training patients for SHAP / LIME)."""
    rng = np.random.default_rng(seed); bi = np.sort(rng.choice(tr, size=min(bank_n, len(tr)), replace=False))
    _, z, _ = forward(model, D, prep, bi, device, cfg["batch"])
    bank = dict(xr=prep.rad(D["Xrad"][bi]), c=prep.clin(D["C"][bi]), z=z, case=D["case"][bi])
    return dict(cfg=cfg, state=model.state_dict(), prep=prep, bank=bank, rad_names=D["rad_names"])

def load_bundle(b, device="cuda"):
    if isinstance(b, str): b = torch.load(b, map_location=device, weights_only=False)
    m = build_model({**b["cfg"], "pretrained": False}, len(b["prep"].sel)).to(device); m.load_state_dict(b["state"]); m.eval()
    return m, b

def predict(model, prep, D, idx, device="cuda", batch=8):
    h, z, beta = forward(model, D, prep, idx, device, batch)
    S = survival(h); days = median_days(S, prep.edges)
    return dict(h=h, z=z, beta=beta, S=S, pred_days=days, S365=S_at(S, prep.edges, 365), risk=-days, cls=os_class_idx(days))

# ====================================================================== metrics
def censor_km(T, E):
    """G(t) = P(censoring time > t), Kaplan-Meier on the censoring indicator."""
    from lifelines import KaplanMeierFitter
    if (E == 0).sum() == 0: return lambda t: np.ones_like(np.asarray(t, float))
    km = KaplanMeierFitter().fit(T, 1 - E)
    return lambda t: np.clip(km.survival_function_at_times(np.asarray(t, float) - 1e-6).values, 0.05, 1)

def td_auc(T, E, score, t, G):
    """Cumulative/dynamic AUC at time t with IPCW (cases: died by t, controls: alive after t)."""
    cases = (T <= t) & (E == 1); ctrl = T > t
    if cases.sum() == 0 or ctrl.sum() == 0: return np.nan
    w = 1 / G(T[cases]); sc, sk = score[cases][:, None], score[ctrl][None, :]
    return float((w[:, None] * ((sc > sk) + 0.5 * (sc == sk))).sum() / (w.sum() * ctrl.sum()))

def brier(T, E, St, t, G):
    a = (T <= t) & (E == 1); b = T > t
    return float((St ** 2 * a / G(T) + (1 - St) ** 2 * b / G(np.full(len(T), t))).mean())

def ibs(T, E, S, edges, G, n=50):
    t_max = min(np.percentile(T[E == 1], 90), edges[-1]); grid = np.linspace(max(T.min(), 1), t_max, n)
    bs = [brier(T, E, S_at(S, edges, t), t, G) for t in grid]
    return float(np.trapezoid(bs, grid) / (grid[-1] - grid[0])) if hasattr(np, "trapezoid") else float(np.trapz(bs, grid) / (grid[-1] - grid[0]))

def metrics(T, E, R, edges, T_train=None, E_train=None):
    G = censor_km(T_train if T_train is not None else T, E_train if E_train is not None else E)
    m = {"C_index": float(concordance_index(T, R["pred_days"], E)), "C_index_1yr_risk": float(concordance_index(T, R["S365"], E))}
    for mo, t in ((12, 365), (18, 548), (24, 730)):
        m[f"AUC_{mo}mo"] = td_auc(T, E, 1 - S_at(R["S"], edges, t), t, G)
    m["IBS"] = ibs(T, E, R["S"], edges, G); m["Brier_1yr"] = brier(T, E, R["S365"], 365, G)
    d = E == 1; y, p = os_class_idx(T[d]), R["cls"][d]
    if d.sum():
        m.update(accuracy=float((y == p).mean()), macro_F1=float(f1_score(y, p, average="macro", labels=[0, 1, 2])),
                 MAE_days=float(np.abs(R["pred_days"][d] - T[d]).mean()))
        for k, nm in enumerate(CLASSES):
            m[f"sens_{nm}"] = float((p[y == k] == k).mean()) if (y == k).any() else np.nan
    return m

def calibration_table(T, E, S365, bins=5, t=365):
    """Mean predicted S(365) per risk quintile vs the Kaplan-Meier S(365) observed in that group."""
    from lifelines import KaplanMeierFitter
    q = pd.qcut(S365, bins, labels=False, duplicates="drop"); rows = []
    for b in np.unique(q):
        m = q == b; km = KaplanMeierFitter().fit(T[m], E[m])
        rows.append({"bin": int(b) + 1, "n": int(m.sum()), "predicted": float(S365[m].mean()), "observed": float(km.survival_function_at_times(t).values[0])})
    return pd.DataFrame(rows)

def confusion(T, E, cls):
    d = E == 1
    return pd.DataFrame(confusion_matrix(os_class_idx(T[d]), cls[d], labels=[2, 1, 0]),
                        index=[f"true {c}" for c in ("SHORT", "MEDIUM", "LONG")], columns=[f"pred {c}" for c in ("SHORT", "MEDIUM", "LONG")])

def logrank_p(T, E, cls):
    from lifelines.statistics import multivariate_logrank_test
    return float(multivariate_logrank_test(T, cls, E).p_value) if len(np.unique(cls)) > 1 else np.nan

# ====================================================================== cross-validation
def folds_for(D, n_folds, seed):
    strat = os_class_idx(D["T"]) * 2 + D["E"].astype(int)
    if np.bincount(strat).min() < n_folds: strat = os_class_idx(D["T"])
    return list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(D["T"], strat))

def run_cv(D, cfg=None, n_folds=5, seed=42, device="cuda", save_dir=None, variants=None, log=print):
    """Proposed model on every fold (bundles saved for RO3) + one-change ablations. Re-running skips finished work."""
    cfg = {**DEFAULT_CFG, **(cfg or {})}; FOLDS = folds_for(D, n_folds, seed)
    oof = pd.DataFrame({"case": D["case"], "OS_days": D["T"], "event": D["E"]}); S_oof = {}
    rows, abl_rows = [], []
    abl_file = os.path.join(save_dir, "ablation_per_fold.csv") if save_dir else None
    done_abl = pd.read_csv(abl_file).to_dict("records") if abl_file and os.path.exists(abl_file) else []
    for f, (tr, te) in enumerate(FOLDS, 1):
        t0 = time.time(); bf = os.path.join(save_dir, f"fold{f}.pt") if save_dir else None
        if bf and os.path.exists(bf):
            model, b = load_bundle(bf, device); prep = b["prep"]; log(f"  fold {f}: loaded {os.path.basename(bf)}")
        else:
            log(f"  fold {f}: training on {len(tr)} patients, testing on {len(te)}")
            model, prep, c2 = train_model(D, tr, cfg, device, seed + f, log); b = make_bundle(model, prep, c2, D, tr, device, seed=seed + f)
            b["test_idx"], b["train_idx"] = te, tr
            if bf: torch.save(b, bf)
        R = predict(model, prep, D, te, device)
        m = metrics(D["T"][te], D["E"][te], R, prep.edges, D["T"][tr], D["E"][tr])
        rows.append({"fold": f, "variant": "Proposed", "n_test": len(te), "n_stage1": prep.n_stage1, "k": len(prep.sel), "K": prep.K, **m})
        for kk in ("pred_days", "S365", "risk", "cls"): oof.loc[te, kk] = R[kk]
        oof.loc[te, "fold"] = f; S_oof[f] = (te, R["S"], prep.edges)
        log(f"  fold {f}: C-index {m['C_index']:.3f} | AUC 12 mo {m['AUC_12mo']:.3f} | IBS {m['IBS']:.3f} | acc {m.get('accuracy', np.nan):.3f} ({time.time() - t0:.0f}s)")
        del model
        for name, ch in (variants or {}).items():
            if any(r["variant"] == name and r["fold"] == f for r in done_abl): continue
            if ch.get("use_deep", True) and D.get("IMG") is None: continue
            mv, pv, _ = train_model(D, tr, {**cfg, **ch}, device, seed + f, log=lambda *a: None)
            Rv = predict(mv, pv, D, te, device); mm = metrics(D["T"][te], D["E"][te], Rv, pv.edges, D["T"][tr], D["E"][tr])
            done_abl.append({"fold": f, "variant": name, **mm}); log(f"    ablation · {name}: C-index {mm['C_index']:.3f}")
            if abl_file: pd.DataFrame(done_abl).to_csv(abl_file, index=False)
            del mv
            if device == "cuda": torch.cuda.empty_cache()
    oof["pred_class"] = oof.cls.astype(int).map(dict(enumerate(CLASSES))); oof["true_class"] = pd.Series(os_class_idx(D["T"])).map(dict(enumerate(CLASSES)))
    per_fold = pd.DataFrame(rows); abl = pd.DataFrame(done_abl)
    return per_fold, abl, oof, S_oof, FOLDS

def ablation_table(per_fold, abl):
    allr = pd.concat([per_fold, abl], ignore_index=True)
    cols = [c for c in ("C_index", "AUC_12mo", "IBS", "accuracy") if c in allr]
    t = allr.groupby("variant")[cols].agg(["mean", "std"])
    if "Proposed" in t.index: t[("dC_index", "vs_full")] = t[("C_index", "mean")] - t.loc["Proposed", ("C_index", "mean")]
    return t

def paired_test(per_fold, abl, metric="C_index"):
    """Fold-wise paired comparison of each variant with the proposed model (Wilcoxon signed-rank; t-test as a check)."""
    from scipy.stats import wilcoxon, ttest_rel
    base = per_fold.set_index("fold")[metric]; out = []
    for v, g in abl.groupby("variant"):
        g = g.set_index("fold")[metric].reindex(base.index).dropna(); b = base.loc[g.index]
        if len(g) < 3: continue
        try: pw = wilcoxon(b, g).pvalue
        except ValueError: pw = np.nan
        out.append({"variant": v, "mean_diff": float((g - b).mean()), "p_wilcoxon": pw, "p_ttest": ttest_rel(b, g).pvalue, "n_folds": len(g)})
    return pd.DataFrame(out)
