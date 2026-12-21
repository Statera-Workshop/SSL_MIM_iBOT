"""ssl_img.py - image self-supervised learning on Crop36, first-pass convergence check (S).

    python p3/ssl_img.py --model simmim   # beit simmim ibot maskfeat convmae spark vicregl data2vec
Pre-training data: Crop36 train crops (FashionLetters36 object crops, 64 px grayscale, labels unused).
Evaluation: linear probe on frozen features (Crop36 train -> test, 36 classes, top-1). Reference: the same probe on
the same architecture with random weights. Pass: pre-training loss decreased and probe accuracy above the reference.
Backbones are small (registry 14.7: ResNet-18 or ViT-Tiny): ViT-Tiny style (dim 192, depth 12, patch 8 -> 8x8
tokens) or ResNet-18 (stem stride 1, 64/32/16/8 maps). Workshop deviations per method in NOTES / result.json.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p3common import common, finish, loss_decreased, make_run, seed  # noqa: E402
from sslkit import (ResNet, ViT, block_mask, ema, extract, jitter, linear_probe, mlp, norm_pix,  # noqa: E402
                    patchify, rand_theta, random_mask, cell_coords, warp)

NOTES = {
    "beit": "BEiT (Bao et al. 2022): blockwise masking 40 %, predict the visual token of masked patches. Workshop: "
            "visual tokens = k-means codebook (512) of 8x8 patch pixels fitted on the train crops, instead of the "
            "DALL-E dVAE tokenizer",
    "simmim": "SimMIM (Xie et al. 2022): random patch masking 60 % with a mask token in the encoder, one linear "
              "head predicts raw pixels of the masked patches, L1 loss",
    "ibot": "iBOT (Zhou et al. 2022): EMA teacher, two global crops, [CLS] self-distillation across views + masked "
            "patch self-distillation (shared head, 1024 prototypes, teacher centring, temperatures 0.04 / 0.1). "
            "Workshop: no multi-crop local views",
    "maskfeat": "MaskFeat (Wei et al. 2022): blockwise masking 40 %, predict HOG (9 orientations, 4x4 cells, "
                "2x2 cells per patch, L2-normalised) of masked patches, MSE",
    "convmae": "ConvMAE (Gao et al. 2022): conv stages at 32 / 16 px with masked convolution + transformer stage "
               "on 8x8 tokens (visible only, 75 % masked), MAE decoder (dim 128, 2 blocks) on normalised pixels. "
               "Workshop: no multi-scale fusion into the decoder",
    "spark": "SparK (Tian et al. 2023): ResNet-18 with sparse masking emulated by re-masking after every stage "
             "(60 % of 8x8 patches), per-scale mask tokens, hierarchical (UNet-style) decoder, normalised-pixel "
             "MSE on masked patches",
    "vicregl": "VICRegL (Bardes et al. 2022): ResNet-18, global VICReg (25/25/1) on pooled embeddings + local "
               "VICReg on 8x8 feature vectors matched by location (crop geometry) and by feature nearest neighbour "
               "(top 20 each), weight 0.75 global / 0.25 local",
    "data2vec": "data2vec (Baevski et al. 2022): EMA teacher (0.998) sees the full crop, student sees a blockwise "
                "60 % masked crop and regresses the mean of the teacher's top-4 block outputs (parameter-free "
                "layer norm) at masked patches, smooth L1",
}
VIT = ("beit", "simmim", "ibot", "maskfeat", "data2vec")


# ------------------------------------------------------------------ method pieces
def kmeans_codebook(x, k, iters=20, n=20000, seed_=777):
    g = torch.Generator(device="cpu").manual_seed(seed_)
    p = patchify(x[torch.randperm(len(x), generator=g)[: max(1, n // 64)].to(x.device)], 8).reshape(-1, 64)
    c = p[torch.randperm(len(p), generator=g)[:k].to(x.device)].clone()
    for _ in range(iters):
        a = torch.cdist(p, c).argmin(1)
        for j in range(k):
            sel = a == j
            if sel.any():
                c[j] = p[sel].mean(0)
    return c


def hog(x):
    """x [N, 1, 64, 64] in [-1, 1] -> [N, 64 patches, 36] (9 unsigned orientations x 2x2 cells of 4x4 px)."""
    kx = torch.tensor([[-1., 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device).view(1, 1, 3, 3)
    gx, gy = F.conv2d(x, kx, padding=1), F.conv2d(x, kx.transpose(2, 3), padding=1)
    mag = (gx ** 2 + gy ** 2).sqrt()
    ang = torch.atan2(gy, gx) % torch.pi
    b = (ang / torch.pi * 9).long().clamp(max=8)
    h = F.one_hot(b[:, 0], 9).permute(0, 3, 1, 2).float() * mag                  # N 9 64 64
    h = F.avg_pool2d(h, 4)                                                         # N 9 16 16
    h = patchify(h, 2)                                                             # N 64 (2*2*9)
    return F.normalize(h, dim=-1)


class DINOHead(nn.Module):
    def __init__(self, d, k=1024):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(d, 512), nn.GELU(), nn.Linear(512, 256))
        self.last = nn.utils.parametrizations.weight_norm(nn.Linear(256, k, bias=False))

    def forward(self, x):
        return self.last(F.normalize(self.mlp(x), dim=-1))


class ConvMAE(nn.Module):
    def __init__(self, dim=192, depth=6, dec_dim=128):
        super().__init__()
        cb = lambda i, o: nn.Sequential(nn.Conv2d(i, o, 3, 1, 1), nn.BatchNorm2d(o), nn.GELU())  # noqa: E731
        self.s1 = nn.Sequential(nn.Conv2d(1, 64, 3, 2, 1), nn.GELU(), cb(64, 64))          # 32 x 32
        self.s2 = nn.Sequential(nn.Conv2d(64, 128, 3, 2, 1), nn.GELU(), cb(128, 128))      # 16 x 16
        self.vit = ViT(img=(16, 16), patch=2, in_ch=128, dim=dim, depth=depth)          # 8 x 8 tokens
        self.dec_in = nn.Linear(dim, dec_dim)
        self.dec_mask = nn.Parameter(torch.zeros(1, 1, dec_dim))
        self.dec_pos = nn.Parameter(torch.randn(1, 64, dec_dim) * 0.02)
        self.dec = nn.ModuleList([nn.TransformerEncoderLayer(dec_dim, 4, 4 * dec_dim, 0.0, "gelu", batch_first=True,
                                                             norm_first=True) for _ in range(2)])
        self.pred = nn.Linear(dec_dim, 64)

    def encode(self, x, vis=None):
        """vis: bool [N, 64] visible patches (None = all)."""
        def up(m, s):
            return F.interpolate(m.float().view(-1, 1, 8, 8), size=s, mode="nearest")
        h = self.s1(x)
        if vis is not None:
            h = h * up(vis, 32)
        h = self.s2(h)
        if vis is not None:
            h = h * up(vis, 16)
        keep = None if vis is None else vis.float().argsort(1, descending=True)[:, : int(vis[0].sum())]
        return self.vit(h, keep=keep), keep

    def forward(self, x, vis):
        t, keep = self.encode(x, vis)
        t = self.dec_in(t[:, 1:])
        full = self.dec_mask.expand(len(x), 64, -1).clone()
        full.scatter_(1, keep[..., None].expand(-1, -1, full.shape[2]), t)
        h = full + self.dec_pos
        for b in self.dec:
            h = b(h)
        return self.pred(h)

    @torch.no_grad()
    def features(self, x):
        t, _ = self.encode(x)
        return torch.cat([t[:, 0], t[:, 1:].mean(1)], 1)


class SparK(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = ResNet(1)
        chs = [64, 64, 128, 256, 512]                                                   # stem, layer1..4
        self.tok = nn.ParameterList([nn.Parameter(torch.zeros(1, c, 1, 1)) for c in chs[1:]])
        self.up = nn.ModuleList([nn.Sequential(nn.ConvTranspose2d(ci, co, 2, 2), nn.BatchNorm2d(co), nn.ReLU(),
                                               nn.Conv2d(co, co, 3, 1, 1), nn.BatchNorm2d(co), nn.ReLU())
                                 for ci, co in ((512, 256), (256, 128), (128, 64))])
        self.head = nn.Conv2d(64, 1, 1)

    def forward(self, x, vis):
        def m(h):
            return F.interpolate(vis.float().view(-1, 1, 8, 8), size=h.shape[-2:], mode="nearest")
        maps = self.enc(x * m(x), masks=m, all_maps=True)                          # layer1..4 (64, 32, 16, 8)
        dense = [f * m(f) + tok * (1 - m(f)) for f, tok in zip(maps, self.tok)]    # densify with mask tokens
        h = dense[3]
        for up, skip in zip(self.up, (dense[2], dense[1], dense[0])):
            h = up(h) + skip
        return self.head(h)

    @torch.no_grad()
    def features(self, x):
        return self.enc(x).mean((2, 3))


def vicreg(a, b, sim=25.0, var=25.0, cov=1.0):
    inv = F.mse_loss(a, b)
    a, b = a - a.mean(0), b - b.mean(0)
    std = lambda z: torch.sqrt(z.var(0) + 1e-4)                                  # noqa: E731
    v = F.relu(1 - std(a)).mean() + F.relu(1 - std(b)).mean()
    n, d = a.shape

    def off(z):
        c = (z.T @ z) / (n - 1)
        return (c.pow(2).sum() - c.diagonal().pow(2).sum()) / d
    return sim * inv + var * v + cov * (off(a) + off(b))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--max-min", type=float, default=90)
    a = ap.parse_args()
    s = seed()
    rng = np.random.default_rng(s)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data, _ = common.load_crops(dev)
    xtr, ytr = data["train"]
    xte, yte = data["test"]
    run = make_run(f"ssl_{a.model}", "SSL_A", "S-train", a.max_min)
    m = a.model

    if m in VIT:
        net = ViT().to(dev)
    elif m == "convmae":
        net = ConvMAE().to(dev)
    elif m == "spark":
        net = SparK().to(dev)
    else:
        net = ResNet(1).to(dev)
    ref_net = copy.deepcopy(net).eval()                                            # random-init reference
    extra = nn.ModuleList()
    if m == "beit":
        codebook = kmeans_codebook(xtr, 512)
        extra.append(nn.Linear(192, 512))
    elif m == "simmim":
        extra.append(nn.Linear(192, 64))
    elif m == "maskfeat":
        extra.append(nn.Linear(192, 36))
    elif m == "data2vec":
        extra.append(nn.Linear(192, 192))
        teacher = copy.deepcopy(net)
    elif m == "ibot":
        extra.append(DINOHead(192))
        teacher, t_head = copy.deepcopy(net), DINOHead(192).to(dev)
        t_head.load_state_dict(extra[0].state_dict())
        center = torch.zeros(1, 1024, device=dev)
    elif m == "vicregl":
        extra.append(mlp(512, 1024, 1024))
        extra.append(nn.Sequential(nn.Conv2d(512, 512, 1), nn.BatchNorm2d(512), nn.ReLU(), nn.Conv2d(512, 256, 1)))
    extra = extra.to(dev)
    params = list(net.parameters()) + list(extra.parameters())
    opt = torch.optim.AdamW(params, 1.5e-4 if m in VIT + ("convmae",) else 1e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 200))

    for step in range(a.steps):
        x = xtr[torch.from_numpy(rng.choice(len(xtr), a.bs, replace=False)).to(dev)]
        n = len(x)
        if m in ("beit", "maskfeat", "data2vec", "simmim"):
            x = warp(x, rand_theta(n, dev, (0.6, 1.0)), (64, 64))
            mask = block_mask(n, 8, 8, 0.6 if m == "data2vec" else 0.4, dev, rng) if m != "simmim" \
                else random_mask(n, 64, 0.6, dev)
            out = net(x, mask=mask)[:, 1:]
            if m == "beit":
                tgt = torch.cdist(patchify(x, 8).reshape(-1, 64), codebook).argmin(1).view(n, 64)
                loss = F.cross_entropy(extra[0](out[mask]), tgt[mask])
            elif m == "simmim":
                loss = F.l1_loss(extra[0](out[mask]), patchify(x, 8)[mask])
            elif m == "maskfeat":
                loss = F.mse_loss(extra[0](out[mask]), hog(x)[mask])
            else:
                with torch.no_grad():
                    _, outs = teacher(x, all_layers=True)
                    tgt = sum(F.layer_norm(o[:, 1:], o.shape[-1:]) for o in outs[-4:]) / 4
                loss = F.smooth_l1_loss(extra[0](out[mask]), tgt[mask], beta=2.0)
        elif m == "ibot":
            v = [jitter(warp(x, rand_theta(n, dev, (0.4, 1.0)), (64, 64))) for _ in range(2)]
            masks = [block_mask(n, 8, 8, float(rng.uniform(0.1, 0.5)), dev, rng) for _ in range(2)]
            with torch.no_grad():
                t_out = [t_head(teacher(vi)) for vi in v]                                  # N 65 K
                t_prob = [F.softmax((t - center) / 0.04, -1) for t in t_out]
            s_out = [extra[0](net(vi, mask=mk)) for vi, mk in zip(v, masks)]
            l_cls = sum(-(t_prob[1 - i][:, 0] * F.log_softmax(s_out[i][:, 0] / 0.1, -1)).sum(-1).mean()
                        for i in range(2)) / 2
            l_mim = sum(-(t_prob[i][:, 1:][masks[i]] * F.log_softmax(s_out[i][:, 1:][masks[i]] / 0.1, -1))
                        .sum(-1).mean() for i in range(2)) / 2
            loss = l_cls + l_mim
            with torch.no_grad():
                center = 0.9 * center + 0.1 * torch.cat([t[:, :1] for t in t_out]).mean(0, keepdim=True)
        elif m == "convmae":
            x = warp(x, rand_theta(n, dev, (0.6, 1.0)), (64, 64))
            vis = ~random_mask(n, 64, 0.75, dev)
            pred = net(x, vis)
            loss = F.mse_loss(pred[~vis], norm_pix(patchify(x, 8))[~vis])
        elif m == "spark":
            x = warp(x, rand_theta(n, dev, (0.6, 1.0)), (64, 64))
            vis = ~random_mask(n, 64, 0.6, dev)
            pred = patchify(net(x, vis), 8)
            loss = F.mse_loss(pred[~vis], norm_pix(patchify(x, 8))[~vis])
        else:                                                                              # vicregl
            th = [rand_theta(n, dev, (0.3, 1.0)) for _ in range(2)]
            v = [jitter(warp(x, t, (64, 64))) for t in th]
            f = [net(vi) for vi in v]                                                      # N 512 8 8
            g = vicreg(extra[0](f[0].mean((2, 3))), extra[0](f[1].mean((2, 3))))
            loc = [extra[1](fi).flatten(2).transpose(1, 2) for fi in f]                    # N 64 256
            c = [cell_coords(t, 8, 8) for t in th]                                         # N 64 2
            d = torch.cdist(c[0], c[1])                                                    # N 64 64
            j = d.argmin(2)
            dmin = d.gather(2, j[..., None])[..., 0]
            top = dmin.topk(20, 1, largest=False).indices
            a1 = loc[0].gather(1, top[..., None].expand(-1, -1, 256)).reshape(-1, 256)
            b1 = loc[1].gather(1, j.gather(1, top)[..., None].expand(-1, -1, 256)).reshape(-1, 256)
            fd = torch.cdist(loc[0].detach(), loc[1].detach())
            jf = fd.argmin(2)
            topf = fd.gather(2, jf[..., None])[..., 0].topk(20, 1, largest=False).indices
            a2 = loc[0].gather(1, topf[..., None].expand(-1, -1, 256)).reshape(-1, 256)
            b2 = loc[1].gather(1, jf.gather(1, topf)[..., None].expand(-1, -1, 256)).reshape(-1, 256)
            loss = 0.75 * g + 0.25 * (vicreg(a1, b1) + vicreg(a2, b2)) / 2
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(params, 3.0)
        opt.step()
        sched.step()
        if m in ("data2vec", "ibot"):
            ema(teacher, net, 0.998 if m == "data2vec" else 0.996)
            if m == "ibot":
                ema(t_head, extra[0], 0.996)
        if step % 25 == 0:
            run.log(step, loss=loss.item())
        if run.out_of_time():
            run.log(step, stopped="time cap")
            break

    net.eval()
    ftr, fte = extract(net.features, xtr), extract(net.features, xte)
    acc = linear_probe(ftr, ytr, fte, yte, 36)
    ref = linear_probe(extract(ref_net.features, xtr), ytr, extract(ref_net.features, xte), yte, 36)
    conv = loss_decreased(run)
    ok = conv and acc > ref
    reason = "converged, probe above random-init" if ok else ("no loss decrease" if not conv else
                                                              "probe not above random-init")
    finish(run, "pass" if ok else "fail", reason, "linear-probe top-1 (36 classes)", acc, ref,
           NOTES[m] + f"; pre-training {step + 1} steps x {a.bs} crops; probe on {len(xtr)} / {len(xte)} crops")


if __name__ == "__main__":
    main()
