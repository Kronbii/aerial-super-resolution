"""LIIF (Chen, Liu, Wang: "Learning Continuous Image Representation with Local Implicit Image
Function", CVPR 2021) with the RDN encoder, for inference at any output size.

Follows the authors' code at https://github.com/yinboc/liif (BSD 3-Clause, Copyright (c) 2020
Yinbo Chen), models/liif.py, models/rdn.py and models/mlp.py, with the same parameter names so
their checkpoint `rdn-liif.pth` loads unchanged. The query loop is batched and device-agnostic.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class RDB_Conv(nn.Module):
    def __init__(self, cin, g):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv2d(cin, g, 3, padding=1), nn.ReLU())

    def forward(self, x):
        return torch.cat((x, self.conv(x)), 1)


class RDB(nn.Module):
    def __init__(self, g0, g, c):
        super().__init__()
        self.convs = nn.Sequential(*[RDB_Conv(g0 + i * g, g) for i in range(c)])
        self.LFF = nn.Conv2d(g0 + c * g, g0, 1)

    def forward(self, x):
        return self.LFF(self.convs(x)) + x


class RDN(nn.Module):
    """RDN config B (16 blocks, 8 layers, growth 64) without its upsampler."""

    def __init__(self, g0=64, d=16, c=8, g=64):
        super().__init__()
        self.D, self.out_dim = d, g0
        self.SFENet1 = nn.Conv2d(3, g0, 3, padding=1)
        self.SFENet2 = nn.Conv2d(g0, g0, 3, padding=1)
        self.RDBs = nn.ModuleList([RDB(g0, g, c) for _ in range(d)])
        self.GFF = nn.Sequential(nn.Conv2d(d * g0, g0, 1), nn.Conv2d(g0, g0, 3, padding=1))

    def forward(self, x):
        f1 = self.SFENet1(x)
        x = self.SFENet2(f1)
        outs = []
        for rdb in self.RDBs:
            x = rdb(x)
            outs.append(x)
        return self.GFF(torch.cat(outs, 1)) + f1


class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_list):
        super().__init__()
        layers, last = [], in_dim
        for h in hidden_list:
            layers += [nn.Linear(last, h), nn.ReLU()]
            last = h
        layers.append(nn.Linear(last, out_dim))
        self.layers = nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)


def make_coord(shape, device):
    """Pixel-centre coordinates in [-1, 1], (H, W, 2) ordered (y, x)."""
    seqs = [-1 + (2 * torch.arange(n, device=device).float() + 1) / n for n in shape]
    return torch.stack(torch.meshgrid(*seqs, indexing="ij"), dim=-1)


class LIIF(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = RDN()
        self.imnet = MLP(self.encoder.out_dim * 9 + 4, 3, [256, 256, 256, 256])

    def query(self, feat, coord, cell):
        """feat (1, C*9, h, w); coord, cell (Q, 2). Local-ensemble prediction, (Q, 3)."""
        h, w = feat.shape[-2:]
        rx, ry = 1 / h, 1 / w
        feat_coord = make_coord((h, w), feat.device).permute(2, 0, 1)[None]
        rel_cell = cell * torch.tensor([h, w], device=feat.device)
        preds, areas = [], []
        for vx in (-1, 1):
            for vy in (-1, 1):
                c = coord.clone()
                c[:, 0] += vx * rx + 1e-6
                c[:, 1] += vy * ry + 1e-6
                c.clamp_(-1 + 1e-6, 1 - 1e-6)
                grid = c.flip(-1)[None, None]
                q_feat = F.grid_sample(feat, grid, mode="nearest", align_corners=False)[0, :, 0].t()
                q_coord = F.grid_sample(feat_coord, grid, mode="nearest", align_corners=False)[0, :, 0].t()
                rel = (coord - q_coord) * torch.tensor([h, w], device=feat.device)
                preds.append(self.imnet(torch.cat([q_feat, rel, rel_cell], dim=-1)))
                areas.append(torch.abs(rel[:, 0] * rel[:, 1]) + 1e-9)
        tot = torch.stack(areas).sum(dim=0)
        areas = [areas[3], areas[2], areas[1], areas[0]]
        return sum(p * (a / tot)[:, None] for p, a in zip(preds, areas))

    @torch.inference_mode()
    def forward(self, x, out_hw, chunk=120_000):
        """x (1, 3, h, w) in [0, 1] -> (1, 3, H, W) in [0, 1] for any (H, W)."""
        H, W = out_hw
        feat = self.encoder((x - 0.5) / 0.5)
        feat = F.unfold(feat, 3, padding=1).view(1, feat.shape[1] * 9, feat.shape[2], feat.shape[3])
        coord = make_coord((H, W), x.device).view(-1, 2)
        cell = torch.tensor([2 / H, 2 / W], device=x.device).expand_as(coord)
        out = torch.cat([self.query(feat, coord[i:i + chunk], cell[i:i + chunk]) for i in range(0, len(coord), chunk)])
        return (out * 0.5 + 0.5).view(H, W, 3).permute(2, 0, 1)[None]


def load_liif(path) -> LIIF:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    m = LIIF()
    m.load_state_dict(ck["model"]["sd"], strict=True)
    return m
