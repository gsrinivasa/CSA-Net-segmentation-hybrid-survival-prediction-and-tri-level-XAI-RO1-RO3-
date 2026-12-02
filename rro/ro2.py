"""RO2 - hybrid survival prediction: two-stage selection (LASSO -> SHAP) + XGBoost (3-class) + DeepSurv (Cox), late fusion.
Everything that learns from data is fitted inside the training folds."""
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import lasso_path
from sklearn.metrics import roc_auc_score, f1_score
from lifelines.utils import concordance_index
import xgboost as xgb, shap, warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

CLASSES = ["LONG", "MEDIUM", "SHORT"]                      # index = risk order 0,1,2
SHORT_DAYS, LONG_DAYS = 304.2, 456.3
def os_class_idx(d): return np.where(d < SHORT_DAYS, 2, np.where(d <= LONG_DAYS, 1, 0))

XGB_PARAMS = dict(n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                  reg_alpha=0.1, reg_lambda=1.0, objective="multi:softprob", num_class=3, eval_metric="mlogloss",
                  tree_method="hist", n_jobs=-1)

# ---------- feature selection ----------
def stage1_lasso(X, y_log, n_keep=150):
    alphas, coefs, _ = lasso_path(X, y_log, n_alphas=100, max_iter=5000)
    nz = (np.abs(coefs) > 0).sum(0)                        # alphas descending -> nz increasing
    i = int(np.argmax(nz >= n_keep)) if (nz >= n_keep).any() else len(nz) - 1
    c = np.abs(coefs[:, i]); idx = np.where(c > 0)[0]
    if len(idx) > n_keep: idx = idx[np.argsort(c[idx])[::-1][:n_keep]]
    if len(idx) == 0: idx = np.arange(X.shape[1])
    return np.sort(idx)

def mean_abs_shap(model, X):
    sv = shap.TreeExplainer(model).shap_values(X)
    sv = np.stack(sv, -1) if isinstance(sv, list) else np.asarray(sv)    # n,f,classes
    return np.abs(sv).mean(axis=tuple(i for i in range(sv.ndim) if i != 1))

def stage2_shap(X, y, k, seed):
    aux = xgb.XGBClassifier(**{**XGB_PARAMS, "n_estimators": 200}, random_state=seed).fit(X, y)
    imp = mean_abs_shap(aux, X); order = np.argsort(imp)[::-1]
    return order[:min(k, X.shape[1])]

# ---------- DeepSurv ----------
class DeepSurvNet(nn.Module):
    def __init__(self, d_in, dropout=0.4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
    def forward(self, x): return self.net(x).squeeze(-1)

def cox_nll(h, t, e):
    o = torch.argsort(t, descending=True); h, e = h[o], e[o]
    log_risk = torch.logcumsumexp(h, 0)
    return -((h - log_risk) * e).sum() / e.sum().clamp(min=1)

def train_deepsurv(Xtr, ttr, etr, Xva=None, tva=None, eva=None, epochs=300, lr=1e-4, batch=32, wd=1e-4, patience=40, seed=0, fixed_epochs=None):
    torch.manual_seed(seed); m = DeepSurvNet(Xtr.shape[1]); opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    X, T, E = map(lambda a: torch.tensor(a, dtype=torch.float32), (Xtr, ttr, etr))
    best, best_ep, best_state, n_ep = np.inf, 0, None, fixed_epochs or epochs
    g = torch.Generator().manual_seed(seed)
    for ep in range(n_ep):
        m.train(); perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), batch):
            b = perm[i:i + batch]
            if E[b].sum() == 0: continue
            loss = cox_nll(m(X[b]), T[b], E[b]); opt.zero_grad(); loss.backward(); opt.step()
        if Xva is not None and fixed_epochs is None:
            m.eval()
            with torch.no_grad():
                vl = cox_nll(m(torch.tensor(Xva, dtype=torch.float32)), torch.tensor(tva, dtype=torch.float32), torch.tensor(eva, dtype=torch.float32)).item()
            if vl < best - 1e-4: best, best_ep, best_state = vl, ep + 1, {k: v.clone() for k, v in m.state_dict().items()}
            elif ep + 1 - best_ep > patience: break
    if best_state is not None: m.load_state_dict(best_state)
    m.best_epoch = best_ep if best_state is not None else n_ep
    return m

def ds_predict(m, X):
    m.eval()
    with torch.no_grad(): return m(torch.tensor(X, dtype=torch.float32)).numpy()

def breslow(h_tr, t_tr, e_tr):
    """Baseline cumulative hazard H0(t) at the unique event times."""
    times = np.unique(t_tr[e_tr == 1]); r = np.exp(h_tr); H = []
    acc = 0.0
    for t in times:
        d = ((t_tr == t) & (e_tr == 1)).sum(); acc += d / r[t_tr >= t].sum(); H.append(acc)
    return times, np.array(H)

def survival_curves(h, times, H0):  # S(t|x) = exp(-H0(t) * exp(h))
    return np.exp(-np.outer(np.exp(h), H0))

def median_days(S, times):
    out = []
    for s in S:
        i = np.where(s <= 0.5)[0]; out.append(times[i[0]] if len(i) else times[-1])
    return np.array(out)

def S_at(S, times, t):
    i = np.searchsorted(times, t, side="right") - 1
    return np.ones(len(S)) if i < 0 else S[:, i]

# ---------- fusion ----------
def xgb_risk(P): return 0.5 * P[:, 1] + 1.0 * P[:, 2]          # 0*LONG + 0.5*MEDIUM + 1*SHORT
def norm_h(h, lo, hi): return np.clip((h - lo) / (hi - lo + 1e-9), 0, 1)
def class_cuts(risk_tr, y_tr):
    """Cut-points so that training-fold class proportions are reproduced (LONG lowest risk, SHORT highest)."""
    p_long, p_med = (y_tr == 0).mean(), (y_tr == 1).mean()
    return np.quantile(risk_tr, [p_long, p_long + p_med])
def risk_to_class(r, cuts): return np.where(r < cuts[0], 0, np.where(r < cuts[1], 1, 2))

# ---------- one fold ----------
def fit_pipeline(Xtr, ytr, ttr, etr, names, k=42, stage1_n=150, alpha=None, seed=0, ds_lr=1e-4, select=True):
    imp = SimpleImputer(strategy="median").fit(Xtr); sc = StandardScaler().fit(imp.transform(Xtr))
    Z = sc.transform(imp.transform(Xtr)); Z = np.nan_to_num(Z)
    if select:
        s1 = stage1_lasso(Z, np.log(ttr), stage1_n); s2 = s1[stage2_shap(Z[:, s1], ytr, k, seed)]
    else:
        s1 = s2 = np.arange(Z.shape[1])
    Zs = Z[:, s2]
    # inner split: early stopping + alpha tuning
    strat = ytr if np.bincount(ytr, minlength=3).min() >= 2 else None
    tr_i, va_i = train_test_split(np.arange(len(Zs)), test_size=0.2, stratify=strat, random_state=seed)
    xg = xgb.XGBClassifier(**XGB_PARAMS, early_stopping_rounds=50, random_state=seed).fit(Zs[tr_i], ytr[tr_i], eval_set=[(Zs[va_i], ytr[va_i])], verbose=False)
    n_trees = max(int(xg.best_iteration) + 1, 20)
    ds = train_deepsurv(Zs[tr_i], ttr[tr_i], etr[tr_i], Zs[va_i], ttr[va_i], etr[va_i], lr=ds_lr, seed=seed)
    h_in = ds_predict(ds, Zs[tr_i]); lo, hi = h_in.min(), h_in.max()
    p_va, h_va = xgb_risk(xg.predict_proba(Zs[va_i])), norm_h(ds_predict(ds, Zs[va_i]), lo, hi)
    grid = np.round(np.arange(0, 1.0001, 0.05), 2)
    curve = [concordance_index(ttr[va_i], -(a * p_va + (1 - a) * h_va), etr[va_i]) for a in grid]
    a_best = float(grid[int(np.argmax(curve))]) if alpha is None else float(alpha)
    # refit on the whole training fold
    xg_f = xgb.XGBClassifier(**{**XGB_PARAMS, "n_estimators": n_trees}, random_state=seed).fit(Zs, ytr)
    ds_f = train_deepsurv(Zs, ttr, etr, fixed_epochs=max(ds.best_epoch, 20), lr=ds_lr, seed=seed)
    h_tr = ds_predict(ds_f, Zs); lo, hi = h_tr.min(), h_tr.max()
    times, H0 = breslow(h_tr, ttr, etr)
    r_tr = a_best * xgb_risk(xg_f.predict_proba(Zs)) + (1 - a_best) * norm_h(h_tr, lo, hi)
    return dict(imp=imp, sc=sc, sel=s2, sel_names=[names[i] for i in s2], n_stage1=len(s1), xgb=xg_f, ds=ds_f, lo=lo, hi=hi,
                alpha=a_best, alpha_curve=curve, times=times, H0=H0, cuts=class_cuts(r_tr, ytr), n_trees=n_trees)

def apply_pipeline(P, X, alpha=None):
    Z = np.nan_to_num(P["sc"].transform(P["imp"].transform(X)))[:, P["sel"]]
    a = P["alpha"] if alpha is None else alpha
    prob = P["xgb"].predict_proba(Z); h = ds_predict(P["ds"], Z)
    risk = a * xgb_risk(prob) + (1 - a) * norm_h(h, P["lo"], P["hi"])
    S = survival_curves(h, P["times"], P["H0"])
    return dict(Z=Z, prob=prob, h=h, risk=risk, cls=risk_to_class(risk, P["cuts"]), xgb_cls=prob.argmax(1),
                pred_days=median_days(S, P["times"]), S365=S_at(S, P["times"], 365))

def metrics(t, e, y, risk, cls, pred_days, S365):
    m = {"accuracy": float((cls == y).mean()), "macro_F1": float(f1_score(y, cls, average="macro")),
         "C_index": float(concordance_index(t, -risk, e)), "MAE_days": float(np.abs(pred_days - t).mean())}
    known = (e == 1) | (t >= 365); y1 = (t < 365).astype(int)
    if known.sum() > 5 and len(np.unique(y1[known])) == 2:
        m["AUC_1yr"] = float(roc_auc_score(y1[known], risk[known]))
        m["Brier_1yr"] = float((((1 - S365[known]) - y1[known]) ** 2).mean())
    return m

def faithfulness(P, X_test, y_test, X_train, top=(1, 3, 5), bottom=10):
    """XGBoost-branch accuracy after replacing SHAP-ranked features by their training mean (0 after scaling)."""
    Z = np.nan_to_num(P["sc"].transform(P["imp"].transform(X_test)))[:, P["sel"]]
    Ztr = np.nan_to_num(P["sc"].transform(P["imp"].transform(X_train)))[:, P["sel"]]
    order = np.argsort(mean_abs_shap(P["xgb"], Ztr))[::-1]
    acc = lambda Zm: float((P["xgb"].predict_proba(Zm).argmax(1) == y_test).mean())
    out = {"baseline": acc(Z)}
    for k in top:
        Zm = Z.copy(); Zm[:, order[:k]] = 0; out[f"-top{k}"] = acc(Zm)
    Zm = Z.copy(); Zm[:, order[-bottom:]] = 0; out[f"-bottom{bottom}"] = acc(Zm)
    return out

def run_cv(X, t, e, names, k=42, stage1_n=150, folds=5, seed=42, ds_lr=1e-4, log=print, ablation=True):
    y = os_class_idx(t)
    if np.bincount(y, minlength=3).min() < folds:
        from sklearn.model_selection import KFold
        log("  (a survival class has fewer patients than folds - using plain KFold)"); skf = KFold(folds, shuffle=True, random_state=seed)
    else:
        skf = StratifiedKFold(folds, shuffle=True, random_state=seed)
    oof = pd.DataFrame(index=range(len(t))); fold_rows, faith_rows, alpha_curves, pipes = [], [], [], []
    for f, (tr, te) in enumerate(skf.split(X, y)):
        P = fit_pipeline(X[tr], y[tr], t[tr], e[tr], names, k, stage1_n, seed=seed + f, ds_lr=ds_lr)
        R = apply_pipeline(P, X[te]); pipes.append(P); alpha_curves.append(P["alpha_curve"])
        row = {"fold": f + 1, "alpha": P["alpha"], "n_stage1": P["n_stage1"], "k": len(P["sel"]), "xgb_trees": P["n_trees"],
               **metrics(t[te], e[te], y[te], R["risk"], R["cls"], R["pred_days"], R["S365"])}
        if ablation:
            for lab, a in (("XGB_only", 1.0), ("DeepSurv_only", 0.0)):
                Ra = apply_pipeline(P, X[te], alpha=a)
                cuts_a = class_cuts(apply_pipeline(P, X[tr], alpha=a)["risk"], y[tr]); cls_a = risk_to_class(Ra["risk"], cuts_a)
                row[f"{lab}_accuracy"] = float((cls_a == y[te]).mean()); row[f"{lab}_C_index"] = float(concordance_index(t[te], -Ra["risk"], e[te]))
            Pn = fit_pipeline(X[tr], y[tr], t[tr], e[tr], names, k, stage1_n, seed=seed + f, ds_lr=ds_lr, select=False)
            Rn = apply_pipeline(Pn, X[te]); row["NoSelection_accuracy"] = float((Rn["cls"] == y[te]).mean())
            row["NoSelection_C_index"] = float(concordance_index(t[te], -Rn["risk"], e[te]))
        fold_rows.append(row); faith_rows.append({"fold": f + 1, **faithfulness(P, X[te], y[te], X[tr])})
        for c in ("risk", "cls", "pred_days", "S365"): oof.loc[te, c] = R[c]
        oof.loc[te, "fold"] = f + 1
        log(f"  fold {f + 1}: acc {row['accuracy']:.3f}  C-index {row['C_index']:.3f}  alpha {P['alpha']:.2f}  k {len(P['sel'])}")
    oof["true_cls"] = y; oof["OS_days"] = t; oof["event"] = e
    return pd.DataFrame(fold_rows), pd.DataFrame(faith_rows), oof, np.array(alpha_curves), pipes
