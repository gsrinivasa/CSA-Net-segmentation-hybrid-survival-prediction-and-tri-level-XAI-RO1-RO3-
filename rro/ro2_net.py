"""RO2 networks: attention-gated VGG16 deep branch, region + slice pooling, branch-weighted fusion and a
discrete-time survival head (PPT slides 15-18).

Input per patient: 8 slices x 7 channels x 128 x 128  (4 MRI: FLAIR, T1, T1ce, T2  +  3 CSA-Net masks: ET, TC, WT).
"""
import torch, torch.nn as nn, torch.nn.functional as F

N_MRI, N_MASK = 4, 3
REGIONS = ("ET", "TC", "WT")


def _adapt_first_conv(conv, in_ch):
    """Replace a 3-channel ImageNet convolution by an in_ch one. MRI channels start from the mean RGB filter;
    the result is scaled so the activation size matches the pretrained one."""
    new = nn.Conv2d(in_ch, conv.out_channels, conv.kernel_size, conv.stride, conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        w = conv.weight.mean(1, keepdim=True)                       # out,1,k,k
        new.weight.copy_(w.repeat(1, in_ch, 1, 1) * 3.0 / in_ch)
        if conv.bias is not None: new.bias.copy_(conv.bias)
    return new


class Backbone(nn.Module):
    """Returns three feature maps (x3, x4, g5) at strides 4/8/16 (VGG16) or 8/16/32 (ResNet50, DenseNet121).
    x3, x4 are gated; g5 is the gating signal. 'Blocks 1-2' are frozen; the new 7-channel first convolution stays
    trainable because its extra channels (masks, 4 MRI) have no ImageNet weights."""
    def __init__(self, name="vgg16_bn", in_ch=7, pretrained=True):
        super().__init__()
        import torchvision.models as tvm
        self.name = name
        if name == "vgg16_bn":
            m = tvm.vgg16_bn(weights=tvm.VGG16_BN_Weights.IMAGENET1K_V1 if pretrained else None).features
            m[0] = _adapt_first_conv(m[0], in_ch)
            # vgg16_bn.features: block1 0-6, block2 7-13, block3 14-23, block4 24-33, block5 34-43 (index of max-pool = 6,13,23,33,43)
            self.stem, self.b3, self.b4, self.b5 = m[:14], m[14:23], m[23:33], m[33:43]   # b3/b4/b5 end before their max-pool
            self.frozen = [m[1:14]]
            self.channels = (256, 512, 512)
        elif name == "resnet50":
            m = tvm.resnet50(weights=tvm.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
            m.conv1 = _adapt_first_conv(m.conv1, in_ch)
            self.stem = nn.Sequential(m.conv1, m.bn1, m.relu, m.maxpool, m.layer1)
            self.b3, self.b4, self.b5 = m.layer2, m.layer3, m.layer4
            self.frozen = [m.bn1, m.layer1]
            self.channels = (512, 1024, 2048)
        elif name == "densenet121":
            f = tvm.densenet121(weights=tvm.DenseNet121_Weights.IMAGENET1K_V1 if pretrained else None).features
            f.conv0 = _adapt_first_conv(f.conv0, in_ch)
            self.stem = nn.Sequential(f.conv0, f.norm0, f.relu0, f.pool0, f.denseblock1, f.transition1)
            self.b3 = f.denseblock2
            self.b4 = nn.Sequential(f.transition2, f.denseblock3)
            self.b5 = nn.Sequential(f.transition3, f.denseblock4, f.norm5, nn.ReLU(inplace=False))
            self.frozen = [f.norm0, f.denseblock1, f.transition1]
            self.channels = (512, 1024, 1024)
        else:
            raise ValueError(name)
        for mod in self.frozen:
            for p in mod.parameters(): p.requires_grad = False

    def train(self, mode=True):
        super().train(mode)
        for mod in self.frozen: mod.eval()                           # frozen BatchNorm keeps ImageNet statistics
        return self

    def forward(self, x):
        x3 = self.b3(self.stem(x)); x4 = self.b4(x3); g5 = self.b5(x4)
        return x3, x4, g5


class AttentionGate(nn.Module):
    """gamma = sigmoid(psi^T ReLU(W_x x + W_g g + b)),  x_hat = gamma * x   (AG-Sononet layout, Schlemper et al. 2019)."""
    def __init__(self, cx, cg, cint):
        super().__init__()
        self.wx = nn.Conv2d(cx, cint, 1, bias=False); self.wg = nn.Conv2d(cg, cint, 1, bias=True)
        self.psi = nn.Conv2d(cint, 1, 1)

    def forward(self, x, g):
        g = F.interpolate(self.wg(g), size=x.shape[-2:], mode="bilinear", align_corners=False)
        gamma = torch.sigmoid(self.psi(F.relu(self.wx(x) + g)))
        return x * gamma, gamma


def region_pool(x, masks, eps=1e-4):
    """z_r = sum_v M_r(v) x(v) / sum_v M_r(v) for r in ET, TC, WT.  x: N,C,h,w ; masks: N,3,H,W -> N,3*C."""
    m = F.adaptive_avg_pool2d(masks, x.shape[-2:])                  # fraction of each cell inside the region
    num = torch.einsum("nchw,nrhw->nrc", x, m)
    den = m.sum((2, 3)).unsqueeze(-1) + eps
    return (num / den).flatten(1)


class GatedAttnPool(nn.Module):
    """a_k = softmax(w^T [tanh(V h_k) * sigmoid(U h_k)]),  z = sum_k a_k h_k   (Ilse et al. 2018)."""
    def __init__(self, d, hidden=128):
        super().__init__()
        self.V, self.U, self.w = nn.Linear(d, hidden), nn.Linear(d, hidden), nn.Linear(hidden, 1)

    def forward(self, h):                                            # h: B,S,d
        a = self.w(torch.tanh(self.V(h)) * torch.sigmoid(self.U(h))).squeeze(-1).softmax(1)
        return (a.unsqueeze(-1) * h).sum(1), a


class DeepBranch(nn.Module):
    def __init__(self, backbone="vgg16_bn", pretrained=True, gates=True, gate_mask=True):
        super().__init__()
        self.bb = Backbone(backbone, N_MRI + N_MASK, pretrained)
        c3, c4, c5 = self.bb.channels
        self.gates, self.gate_mask = gates, gate_mask
        cg = c5 + (N_MASK if gate_mask else 0)
        self.ag3, self.ag4 = AttentionGate(c3, cg, c3 // 2), AttentionGate(c4, cg, c4 // 2)
        self.dim = 3 * (c3 + c4)                                     # ET/TC/WT pooled features of both gated levels
        self.c3, self.c4 = c3, c4
        self.slice_pool = GatedAttnPool(self.dim)

    def forward(self, x, keep=False):                                # x: B,S,7,H,W
        B, S = x.shape[:2]; xs = x.flatten(0, 1); masks = xs[:, N_MRI:]
        x3, x4, g5 = self.bb(xs)
        g = torch.cat([g5, F.adaptive_avg_pool2d(masks, g5.shape[-2:])], 1) if self.gate_mask else g5
        if self.gates:
            x3h, gam3 = self.ag3(x3, g); x4h, gam4 = self.ag4(x4, g)
        else:
            x3h, x4h, gam3, gam4 = x3, x4, None, None
        h = torch.cat([region_pool(x3h, masks), region_pool(x4h, masks)], 1).view(B, S, -1)
        z, a = self.slice_pool(h)
        extra = dict(gamma3=gam3, gamma4=gam4, g5=g5, slice_w=a) if keep else {}
        return z, extra

    def group_slices(self):
        """Index ranges of the ET / TC / WT parts of z (used to explain 'ET deep features' etc. in RO3)."""
        c3, c4 = self.c3, self.c4; out = {}
        for i, r in enumerate(REGIONS):
            out[r] = list(range(i * c3, (i + 1) * c3)) + list(range(3 * c3 + i * c4, 3 * c3 + (i + 1) * c4))
        return out


class FusionSurvivalNet(nn.Module):
    """beta = softmax(w^T [P_r x_r ; P_d z ; P_c c]),  u = sum_b beta_b P_b x_b,  h_j = sigmoid(w_j^T u + b_j)."""
    def __init__(self, n_rad=42, n_clin=4, K=10, d=64, use_rad=True, use_deep=True, use_clin=True,
                 backbone="vgg16_bn", pretrained=True, gates=True, gate_mask=True, dropout=0.5):
        super().__init__()
        self.use = {"rad": use_rad and n_rad > 0, "deep": use_deep, "clin": use_clin}
        self.deep = DeepBranch(backbone, pretrained, gates, gate_mask) if use_deep else None
        self.P = nn.ModuleDict()
        if self.use["rad"]: self.P["rad"] = nn.Sequential(nn.Linear(n_rad, d), nn.ReLU())
        if use_deep: self.P["deep"] = nn.Sequential(nn.Linear(self.deep.dim, d), nn.ReLU())
        if use_clin: self.P["clin"] = nn.Sequential(nn.Linear(n_clin, d), nn.ReLU())
        self.branches = list(self.P.keys())
        self.w = nn.Linear(d * len(self.branches), len(self.branches))
        self.drop = nn.Dropout(dropout); self.head = nn.Linear(d, K); self.K = K

    def fuse_head(self, xr=None, z=None, c=None):
        """Fusion + survival head from the three branch inputs (no image pass): what SHAP / LIME explain."""
        src = {"rad": xr, "deep": z, "clin": c}
        p = [self.P[b](src[b]) for b in self.branches]
        beta = self.w(torch.cat(p, 1)).softmax(1)
        u = sum(beta[:, i:i + 1] * p[i] for i in range(len(p)))
        return torch.sigmoid(self.head(self.drop(u))), beta

    def forward(self, img=None, xr=None, c=None, keep=False):
        z, extra = self.deep(img, keep) if self.deep is not None else (None, {})
        haz, beta = self.fuse_head(xr, z, c)
        return haz, dict(z=z, beta=beta, **extra)
