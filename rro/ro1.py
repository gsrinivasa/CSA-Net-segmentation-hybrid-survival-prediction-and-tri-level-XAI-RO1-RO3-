"""RO1 - CSA-Net: 2.5D segmentation with Cross-Slice Attention (CSA) + In-Slice Attention (ISA) + ViT bottleneck.
EfficientNet-B0 encoder shared by the previous / centre / next slice; CNN decoder with skip connections from the centre slice."""
import os, json, time, random, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import nibabel as nib
from .data import load_cached, to_full_volume

# ---------------- model ----------------
class SliceAttention(nn.Module):
    """Multi-head attention between token maps; residual on the query."""
    def __init__(self, c, heads=4):
        super().__init__(); self.nq, self.nkv = nn.LayerNorm(c), nn.LayerNorm(c)
        self.attn = nn.MultiheadAttention(c, heads, batch_first=True)
    def forward(self, q, kv):
        B, C, H, W = q.shape
        tq, tkv = q.flatten(2).transpose(1, 2), kv.flatten(2).transpose(1, 2)
        out, _ = self.attn(self.nq(tq), self.nkv(tkv), self.nkv(tkv))
        return (tq + out).transpose(1, 2).reshape(B, C, H, W)

class Up(nn.Module):
    """Decoder block: 2x transposed convolution, concatenate the encoder skip, two 3x3 convolutions."""
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, kernel_size=2, stride=2)
        self.conv = nn.Sequential(nn.Conv2d(cout + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                                  nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))
    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None: x = torch.cat([x, skip], 1)
        return self.conv(x)

class CSANet(nn.Module):
    def __init__(self, n_classes=4, in_ch=4, d=256, vit_layers=4, vit_heads=8, pretrained=True, use_csa=True, use_isa=True):
        super().__init__()
        import timm
        self.enc = timm.create_model("efficientnet_b0", pretrained=pretrained, features_only=True,
                                     in_chans=in_ch, out_indices=(0, 1, 2, 3))        # strides 2,4,8,16
        ch = self.enc.feature_info.channels()                                          # [16,24,40,112]
        cb = ch[-1]; self.use_csa, self.use_isa = use_csa, use_isa
        self.csa = SliceAttention(cb); self.isa = SliceAttention(cb)
        self.fuse = nn.Conv2d(cb * 3, d, 1)
        layer = nn.TransformerEncoderLayer(d, vit_heads, d * 2, dropout=0.1, batch_first=True, norm_first=True)
        self.vit = nn.TransformerEncoder(layer, vit_layers)                             # ViT with 1x1 patches
        self.pos = nn.Parameter(torch.zeros(1, 256, d)); nn.init.trunc_normal_(self.pos, std=0.02)
        self.up1, self.up2, self.up3 = Up(d, ch[2], 128), Up(128, ch[1], 64), Up(64, ch[0], 32)
        self.up4 = Up(32, 0, 16); self.head = nn.Conv2d(16, n_classes, 1)

    def attend(self, fb):                       # fb: B,3,C,h,w bottleneck features of (prev, centre, next)
        F_P, F_C, F_N = fb[:, 0], fb[:, 1], fb[:, 2]
        # centre slice as key-value (best variant in RRM2 Table 11): neighbours query the centre slice
        CSA_CP = self.csa(F_P, F_C) if self.use_csa else F_C   # Cross-Slice Attention: previous <-> centre
        CSA_CN = self.csa(F_N, F_C) if self.use_csa else F_C   # Cross-Slice Attention: next <-> centre
        ISA = self.isa(F_C, F_C) if self.use_isa else F_C      # In-Slice Attention on the centre slice
        return torch.cat([CSA_CP, CSA_CN, ISA], 1)              # F_concat

    def forward(self, x):                       # x: B,3,4,H,W  (prev, centre, next)
        B, S, C, H, W = x.shape
        feats = self.enc(x.reshape(B * S, C, H, W))            # shared EfficientNet-B0 encoder
        f = [t.reshape(B, S, *t.shape[1:]) for t in feats]
        z = self.fuse(self.attend(f[3]))
        b, d, h, w = z.shape
        t = z.flatten(2).transpose(1, 2)
        pos = self.pos if self.pos.shape[1] == h * w else \
            F.interpolate(self.pos[:, :256].transpose(1, 2).reshape(1, d, 16, 16), size=(h, w), mode="bilinear",
                          align_corners=False).flatten(2).transpose(1, 2)
        t = self.vit(t + pos[:, :h * w])
        z = t.transpose(1, 2).reshape(b, d, h, w)
        y = self.up1(z, f[2][:, 1]); y = self.up2(y, f[1][:, 1]); y = self.up3(y, f[0][:, 1]); y = self.up4(y)
        return self.head(y)

def gflops(model, crop, device):
    from torch.utils.flop_counter import FlopCounterMode
    model.eval(); x = torch.zeros(1, 3, 4, crop, crop, device=device)
    with torch.no_grad(), FlopCounterMode(display=False) as fc: model(x)
    return fc.get_total_flops() / 1e9

# ---------------- data ----------------
def stack_slices(img, z):
    D = img.shape[0]; idx = [max(z - 1, 0), z, min(z + 1, D - 1)]
    return np.asarray(img[idx], dtype=np.float32)                                    # 3,4,h,w

class SliceDataset(torch.utils.data.Dataset):
    def __init__(self, cache_dir, metas, cases, n_samples, tumor_frac=0.7, augment=True, seed=0):
        self.cache_dir, self.metas, self.cases = cache_dir, metas, list(cases)
        self.n, self.tf, self.aug = n_samples, tumor_frac, augment
        self.rng = random.Random(seed)
    def __len__(self): return self.n
    def __getitem__(self, i):
        cid = self.rng.choice(self.cases); m = self.metas[cid]
        zs = m["tumor_z"] if (m["tumor_z"] and self.rng.random() < self.tf) else (m["brain_z"] or [m["shape"][2] // 2])
        z = self.rng.choice(zs); img, seg = load_cached(self.cache_dir, cid)
        x = stack_slices(img, z); y = np.asarray(seg[z], dtype=np.int64)
        if self.aug:
            if self.rng.random() < 0.5: x, y = x[..., ::-1], y[..., ::-1]
            if self.rng.random() < 0.5: x, y = x[..., ::-1, :], y[::-1, :]
            x = x * self.rng.uniform(0.9, 1.1) + self.rng.uniform(-0.1, 0.1)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.from_numpy(np.ascontiguousarray(y))

# ---------------- loss ----------------
def dice_ce_loss(logits, y, n_classes=4):
    ce = F.cross_entropy(logits, y)
    p = logits.float().softmax(1); oh = F.one_hot(y, n_classes).permute(0, 3, 1, 2).float()
    inter = (p * oh).sum((0, 2, 3)); den = p.sum((0, 2, 3)) + oh.sum((0, 2, 3))
    dice = 1 - ((2 * inter + 1) / (den + 1))[1:].mean()                              # foreground classes
    return 0.5 * dice + 0.5 * ce

# ---------------- train / predict ----------------
def train_fold(cache_dir, metas, train_cases, ckpt, epochs=30, samples=4000, batch=16, lr=3e-4,
               pretrained=True, device="cuda", workers=2, seed=42, log=print, **model_kw):
    torch.manual_seed(seed); np.random.seed(seed)
    model = CSANet(pretrained=pretrained, **model_kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * max(1, samples // batch), pct_start=0.1)
    use_amp = device == "cuda"; scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    hist = []
    for ep in range(epochs):
        ds = SliceDataset(cache_dir, metas, train_cases, samples, seed=seed * 1000 + ep)
        dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=workers, drop_last=True,
                                         pin_memory=use_amp, persistent_workers=False)
        model.train(); tot, n, t0 = 0.0, 0, time.time()
        for x, y in dl:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                loss = dice_ce_loss(model(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item() * len(x); n += len(x)
        hist.append(tot / max(n, 1)); log(f"  epoch {ep + 1}/{epochs}  loss {hist[-1]:.4f}  ({time.time() - t0:.0f}s)")
    torch.save({"state": model.state_dict(), "model_kw": model_kw, "loss": hist}, ckpt)
    return model, hist

@torch.no_grad()
def predict_case(model, cache_dir, meta, device="cuda", batch=24, et_min_voxels=50):
    model.eval(); img, _ = load_cached(cache_dir, meta["case"]); D = img.shape[0]; out = []
    for s in range(0, D, batch):
        x = torch.from_numpy(np.stack([stack_slices(img, z) for z in range(s, min(s + batch, D))])).to(device)
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=device == "cuda"):
            lo = model(x) + model(x.flip(-1)).flip(-1)                               # flip test-time augmentation
        out.append(lo.argmax(1).cpu().numpy().astype(np.uint8))
    pred = np.concatenate(out)                                                       # D,h,w  labels 0..3
    if (pred == 3).sum() < et_min_voxels: pred[pred == 3] = 1                       # tiny ET -> necrosis (standard BraTS post-processing)
    return pred

def save_prediction(pred_dhw, meta, path):
    full = to_full_volume(pred_dhw, meta)
    nib.save(nib.Nifti1Image(full, np.array(meta["affine"])), path)


@torch.no_grad()
def predict_case_ensemble(models, cache_dir, meta, device="cuda", batch=24, et_min_voxels=50):
    """External test: average the logits of the 5 frozen fold models (each with flip TTA)."""
    for m in models: m.eval()
    img, _ = load_cached(cache_dir, meta["case"]); D = img.shape[0]; out = []
    for s in range(0, D, batch):
        x = torch.from_numpy(np.stack([stack_slices(img, z) for z in range(s, min(s + batch, D))])).to(device)
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.float16, enabled=device == "cuda"):
            lo = sum(m(x).float() + m(x.flip(-1)).flip(-1).float() for m in models)
        out.append(lo.argmax(1).cpu().numpy().astype(np.uint8))
    pred = np.concatenate(out)
    if (pred == 3).sum() < et_min_voxels: pred[pred == 3] = 1
    return pred
