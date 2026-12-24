"""IMDN (Hui et al., "Lightweight Image Super-Resolution with Information
Multi-distillation Network", ACM MM 2019).

The layers and parameter names follow the authors' code at
https://github.com/Zheng222/IMDN (model/architecture.py and model/block.py),
so their released checkpoints load unchanged. That repository declares no
licence; see NOTICE.md. Only the IMDN network itself is kept here, and
`upscale` may be any integer (the authors ship x2, x3 and x4).
"""

import torch
import torch.nn as nn


def conv_layer(cin: int, cout: int, k: int, stride: int = 1, bias: bool = True) -> nn.Conv2d:
    return nn.Conv2d(cin, cout, k, stride, padding=(k - 1) // 2, bias=bias)


def _stdv_channels(f: torch.Tensor) -> torch.Tensor:
    mean = f.mean(dim=(2, 3), keepdim=True)
    return (f - mean).pow(2).mean(dim=(2, 3), keepdim=True).pow(0.5)


class CCALayer(nn.Module):
    """Contrast-aware channel attention."""

    def __init__(self, channel: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel, channel // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel // reduction, channel, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        # The weights come from statistics of the whole input, so a window of a large scene gets
        # different weights from its neighbour and the two do not join (AUDIT.md, F2). For large scenes
        # satsr/enhance.py first records each window's weights, then sets `field`: a function that
        # returns the weights to use at every pixel of this input, (1, C, H, W).
        field = getattr(self, "field", None)
        if field is not None:
            return x * field(x)
        w = self.conv_du(_stdv_channels(x) + self.avg_pool(x))
        record = getattr(self, "record", None)
        if record is not None:
            record.append(w.detach())
        return x * w


class IMDModule(nn.Module):
    def __init__(self, in_channels: int, distillation_rate: float = 0.25):
        super().__init__()
        self.distilled = int(in_channels * distillation_rate)
        self.remaining = in_channels - self.distilled
        self.c1 = conv_layer(in_channels, in_channels, 3)
        self.c2 = conv_layer(self.remaining, in_channels, 3)
        self.c3 = conv_layer(self.remaining, in_channels, 3)
        self.c4 = conv_layer(self.remaining, self.distilled, 3)
        self.act = nn.LeakyReLU(0.05, inplace=True)
        self.c5 = conv_layer(in_channels, in_channels, 1)
        self.cca = CCALayer(self.distilled * 4)

    def forward(self, x):
        split = (self.distilled, self.remaining)
        d1, r1 = torch.split(self.act(self.c1(x)), split, dim=1)
        d2, r2 = torch.split(self.act(self.c2(r1)), split, dim=1)
        d3, r3 = torch.split(self.act(self.c3(r2)), split, dim=1)
        out = torch.cat([d1, d2, d3, self.c4(r3)], dim=1)
        return self.c5(self.cca(out)) + x


class IMDN(nn.Module):
    def __init__(self, in_nc: int = 3, nf: int = 64, num_modules: int = 6, out_nc: int = 3, upscale: int = 4):
        super().__init__()
        self.upscale = upscale
        self.fea_conv = conv_layer(in_nc, nf, 3)
        for i in range(1, num_modules + 1):
            setattr(self, f"IMDB{i}", IMDModule(nf))
        self.num_modules = num_modules
        self.c = nn.Sequential(nn.Conv2d(nf * num_modules, nf, 1), nn.LeakyReLU(0.05, inplace=True))
        self.LR_conv = conv_layer(nf, nf, 3)
        self.upsampler = nn.Sequential(conv_layer(nf, out_nc * upscale**2, 3), nn.PixelShuffle(upscale))

    def forward(self, x):
        fea = self.fea_conv(x)
        outs, h = [], fea
        for i in range(1, self.num_modules + 1):
            h = getattr(self, f"IMDB{i}")(h)
            outs.append(h)
        out_b = self.c(torch.cat(outs, dim=1))
        return self.upsampler(self.LR_conv(out_b) + fea)


def load_state(path, strip_module: bool = True) -> dict:
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    state = ckpt.get("model_state_dict") or ckpt.get("state_dict") or ckpt
    if strip_module:
        state = {k.removeprefix("module."): v for k, v in state.items()}
    return state
