"""Methods under test. Each one maps a uint8 RGB LR image (h, w, 3) to a uint8 SR image (sh, sw, 3).

    from satsr.methods import build
    m = build("imdn_div2k", device="cuda")
    sr = m.upscale(lr, 10)
"""

import hashlib
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np
import torch

from . import protocol
from .models.imdn_arch import IMDN, load_state


def resize_bicubic(img: np.ndarray, w: int, h: int) -> np.ndarray:
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_CUBIC)


def state_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class Method:
    name: str
    label: str
    family: str  # "interpolation", "regression CNN", "regression transformer", "GAN", "diffusion"
    native_scales: tuple[int, ...] = ()

    def supports(self, scale: int) -> bool:
        return True

    def upscale(self, lr: np.ndarray, scale: int) -> np.ndarray:
        raise NotImplementedError

    def info(self) -> dict:
        return {"name": self.name, "label": self.label, "family": self.family}

    def fingerprint(self) -> str:
        """Changes when the method would give different output: stored scores are kept only while it matches."""
        return self.label


class Interp(Method):
    """Interpolation, optionally sharpened (unsharp mask, sigma 0.4 input pixels). The sharpened versions
    are controls: they add contrast and no information, so a score they do well on is not a score of
    recovered detail."""

    def __init__(self, name: str, label: str, flag: int, sharpen: float = 0.0):
        self.name, self.label, self.family, self.flag, self.sharpen = name, label, "interpolation", flag, sharpen

    def upscale_to(self, lr: np.ndarray, h: int, w: int) -> np.ndarray:
        x = cv2.resize(lr, (w, h), interpolation=self.flag)
        if not self.sharpen:
            return x
        f = x.astype(np.float32)
        f += self.sharpen * (f - cv2.GaussianBlur(f, (0, 0), 0.4 * h / lr.shape[0]))
        return np.clip(np.rint(f), 0, 255).astype(np.uint8)

    def upscale(self, lr, scale):
        return self.upscale_to(lr, lr.shape[0] * scale, lr.shape[1] * scale)


@dataclass
class NetSR(Method):
    """A network with one checkpoint per native scale, applied as a plan of native steps.

    plans maps a target scale to the native scales applied in sequence. When
    their product falls short of the target, OpenCV bicubic covers the rest.
    """

    name: str
    label: str
    family: str
    loaders: dict[int, Callable[[], torch.nn.Module]]
    plans: dict[int, list[int]] = field(default_factory=dict)
    device: str = "cpu"
    fp16: bool = False
    source: str = ""
    max_tile: int = 0  # LR tile edge for tiled inference; 0 = whole image at once
    _models: dict = field(default_factory=dict, repr=False)

    @property
    def native_scales(self):
        return tuple(sorted(self.loaders))

    def plan(self, scale: int) -> list[int]:
        if scale in self.plans:
            return self.plans[scale]
        if scale in self.loaders:
            return [scale]
        below = [s for s in self.loaders if s <= scale]
        return [max(below)] if below else []

    def supports(self, scale):
        return bool(self.plan(scale))

    def model(self, s: int) -> torch.nn.Module:
        if s not in self._models:
            m = self.loaders[s]().to(self.device).eval()
            self._models[s] = m
        return self._models[s]

    @torch.inference_mode()
    def forward_tensor(self, x: torch.Tensor, s: int) -> torch.Tensor:
        m = self.model(s)
        # Networks whose authors do not support float16 (SwinIR, HAT) run their
        # reduced-precision path in bfloat16 instead.
        dtype = torch.float16 if getattr(m, "supports_half", True) else torch.bfloat16
        with torch.autocast("cuda", dtype=dtype, enabled=self.fp16 and x.is_cuda):
            if self.max_tile and max(x.shape[-2:]) > self.max_tile:
                y = tiled_forward(m, x, s, self.max_tile)
            else:
                y = m(x)
        return y.float()

    @torch.inference_mode()
    def step(self, img: np.ndarray, s: int) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(img)).to(self.device)
        x = x.permute(2, 0, 1)[None].float().div_(255.0)
        y = self.forward_tensor(x, s)
        y = y.clamp_(0, 1).mul_(255.0).round_().to(torch.uint8)
        return y[0].permute(1, 2, 0).cpu().numpy()

    def upscale(self, lr, scale):
        x = lr
        for s in self.plan(scale):
            x = self.step(x, s)
        h, w = lr.shape[:2]
        if x.shape[:2] != (h * scale, w * scale):
            x = resize_bicubic(x, w * scale, h * scale)
        return x

    def fingerprint(self):
        """SHA-256 of the x2 and x4 weights (the ones finerun uses)."""
        return "+".join(f"x{s}:{state_sha256(self.model(s))[:16]}" for s in self.native_scales if s <= 4)

    def info(self):
        out = super().info()
        out["source"] = self.source
        out["native_scales"] = list(self.native_scales)
        out["plans"] = {str(s): self.plan(s) for s in protocol.SCALES if self.supports(s)}
        out["weights"] = {}
        for s in self.native_scales:
            m = self.model(s)
            out["weights"][str(s)] = {
                "params": sum(p.numel() for p in m.parameters()),
                "state_sha256": state_sha256(m),
            }
        return out


class ArbSR(Method):
    """A network that writes the output at any size in one pass (continuous-scale SR)."""

    family = "regression CNN, continuous scale"
    native_scales = ()

    def __init__(self, name, label, loader, device="cpu", source=""):
        self.name, self.label, self.loader, self.device, self.source = name, label, loader, device, source
        self._model = None

    def model(self):
        if self._model is None:
            self._model = self.loader().to(self.device).eval()
        return self._model

    @torch.inference_mode()
    def upscale_to(self, lr: np.ndarray, h: int, w: int) -> np.ndarray:
        x = torch.from_numpy(np.ascontiguousarray(lr)).to(self.device).permute(2, 0, 1)[None].float().div_(255.0)
        y = self.model()(x, (h, w)).clamp_(0, 1).mul_(255.0).round_().to(torch.uint8)
        return y[0].permute(1, 2, 0).cpu().numpy()

    def upscale(self, lr, scale):
        return self.upscale_to(lr, lr.shape[0] * scale, lr.shape[1] * scale)

    def fingerprint(self):
        return "any:" + state_sha256(self.model())[:16]

    def info(self):
        out = super().info()
        out["source"] = self.source
        out["params"] = {"any": sum(p.numel() for p in self.model().parameters())}
        return out


def _liif(device, fp16):
    def load():
        from .models.liif_arch import load_liif
        from .weights import path_of
        return load_liif(path_of("liif_rdn"))
    return ArbSR("liif", "LIIF, RDN encoder (DIV2K, continuous scale)", load, device, "https://github.com/yinboc/liif")


def _phase2(arch: str, label: str, name: str | None = None):
    """A model trained by satsr/train2.py: weights/phase2/<name>.pth (default <arch>_p2), x4 from a 0.5 m input."""
    name = name or f"{arch}_p2"

    def make(device, fp16):
        path = protocol.WEIGHTS_DIR / "phase2" / f"{name}.pth"

        def load():
            sd = torch.load(path, map_location="cpu", weights_only=True)
            if arch == "imdn":
                m = IMDN(upscale=4)
                m.load_state_dict(sd, strict=True)
                return m
            from spandrel import ModelLoader
            from .weights import path_of
            desc = ModelLoader().load_from_file(path_of({"hat": "hat_x4", "dat": "dat_x4"}[arch]))
            desc.model.load_state_dict(sd, strict=True)
            return _Spandrel(desc)
        loaders = {4: load} if path.exists() else {}
        return NetSR(name, label, "regression CNN" if arch == "imdn" else "regression transformer",
                     loaders, device=device, fp16=fp16, source="satsr/train2.py", max_tile=0 if arch == "imdn" else 128)
    return make


def tiled_forward(model, x: torch.Tensor, scale: int, tile: int, overlap: int = 16) -> torch.Tensor:
    """Run model over overlapping LR tiles and keep each tile's interior."""
    _, c, h, w = x.shape
    out = None
    step = tile - 2 * overlap
    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            ya, xa = max(y0 - overlap, 0), max(x0 - overlap, 0)
            yb, xb = min(y0 + step + overlap, h), min(x0 + step + overlap, w)
            y = model(x[:, :, ya:yb, xa:xb])
            if out is None:
                out = y.new_zeros(1, y.shape[1], h * scale, w * scale)
            ye, xe = min(y0 + step, h), min(x0 + step, w)
            out[:, :, y0 * scale: ye * scale, x0 * scale: xe * scale] = y[
                :, :, (y0 - ya) * scale: (ye - ya) * scale, (x0 - xa) * scale: (xe - xa) * scale
            ]
    return out


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

def _imdn_loader(path, upscale):
    def load():
        m = IMDN(upscale=upscale)
        m.load_state_dict(load_state(path), strict=True)
        return m
    return load


def _imdn_div2k(device, fp16, cascade=False):
    d = protocol.WEIGHTS_DIR / "imdn"
    loaders = {s: _imdn_loader(d / f"IMDN_x{s}.pth", s) for s in (2, 3, 4)}
    if cascade:
        return NetSR(
            "imdn_div2k_cascade", "IMDN, DIV2K weights, cascaded x2 steps", "regression CNN",
            loaders, plans={2: [2], 4: [2, 2], 10: [2, 2, 2]}, device=device, fp16=fp16,
            source="https://github.com/Zheng222/IMDN (checkpoints/IMDN_x*.pth)",
        )
    return NetSR(
        "imdn_div2k", "IMDN, DIV2K weights (off the shelf)", "regression CNN",
        loaders, plans={10: [4]}, device=device, fp16=fp16,
        source="https://github.com/Zheng222/IMDN (checkpoints/IMDN_x*.pth)",
    )


def _imdn_tuned(kind: str, label: str):
    """IMDN fine-tuned by satsr/train.py: weights/imdn_sat/imdn_<kind>_x<s>.pth for each trained scale."""
    def make(device, fp16):
        d = protocol.WEIGHTS_DIR / "imdn_sat"
        loaders = {s: _imdn_loader(d / f"imdn_{kind}_x{s}.pth", s)
                   for s in protocol.SCALES if (d / f"imdn_{kind}_x{s}.pth").exists()}
        return NetSR(f"imdn_{kind}", label, "regression CNN", loaders, device=device, fp16=fp16,
                     source="satsr/train.py")
    return make


_imdn_sat = _imdn_tuned("sat", "IMDN, fine-tuned on satellite tiles, simulated sensor blur (this repo)")


class _Spandrel(torch.nn.Module):
    """A spandrel ImageModelDescriptor as a plain module (it pads to the model's size rules)."""

    def __init__(self, desc):
        super().__init__()
        self.desc = desc
        self.inner = desc.model
        self.supports_half = desc.supports_half

    def forward(self, x):
        return self.desc(x)


def _spandrel_loader(weight_name: str):
    def load():
        from spandrel import ModelLoader

        from .weights import path_of
        return _Spandrel(ModelLoader().load_from_file(path_of(weight_name)))
    return load


def _spandrel_method(name, label, family, natives: dict[int, str], plans=None, source="", max_tile=0):
    def make(device, fp16):
        return NetSR(name, label, family, {s: _spandrel_loader(w) for s, w in natives.items()},
                     plans=plans or {}, device=device, fp16=fp16, source=source, max_tile=max_tile)
    return make


REGISTRY: dict[str, Callable[..., Method]] = {
    "bicubic": lambda device, fp16: Interp("bicubic", "Bicubic (OpenCV)", cv2.INTER_CUBIC),
    "lanczos": lambda device, fp16: Interp("lanczos", "Lanczos-4 (OpenCV)", cv2.INTER_LANCZOS4),
    "bicubic_sharp1": lambda device, fp16: Interp("bicubic_sharp1", "Bicubic + sharpening, mild (control)", cv2.INTER_CUBIC, 1.0),
    "bicubic_sharp2": lambda device, fp16: Interp("bicubic_sharp2", "Bicubic + sharpening, strong (control)", cv2.INTER_CUBIC, 2.0),
    "imdn_div2k": lambda device, fp16: _imdn_div2k(device, fp16),
    "imdn_div2k_cascade": lambda device, fp16: _imdn_div2k(device, fp16, cascade=True),
    "imdn_sat": _imdn_sat,
    "imdn_real": _imdn_tuned("real", "IMDN, fine-tuned on real satellite pairs (this repo)"),
    "imdn_mix": _imdn_tuned("mix", "IMDN, fine-tuned on real pairs + random blur and noise (this repo)"),
    "liif": _liif,
    "imdn_p2": _phase2("imdn", "IMDN, phase-2 training (Catalan 10 cm, measured blur)"),
    "imdn_p2r": _phase2("imdn", "IMDN, phase 2 fine-tuned on real satellite/aerial pairs (Hurricane Melissa, Jamaica)", "imdn_p2r"),
    "imdn_p2c": _phase2("imdn", "IMDN, phase 2 fine-tuned on real pairs, detail only, brightness tied to the input", "imdn_p2c"),
    "hat_p2": _phase2("hat", "HAT, phase-2 training (same data and recipe; stopped at 6,000 of 30,000 iterations, curve flat from 2,000)"),
    "swinir": _spandrel_method(
        "swinir", "SwinIR-M, classical (DF2K)", "regression transformer",
        {2: "swinir_m_x2", 4: "swinir_m_x4", 8: "swinir_m_x8"}, plans={10: [8]},
        source="https://github.com/JingyunLiang/SwinIR (v0.0 release)", max_tile=192),
    "swinir_real": _spandrel_method(
        "swinir_real", "SwinIR-M, real-world degradations, PSNR loss", "regression transformer",
        {4: "swinir_real_x4_psnr"}, plans={10: [4]},
        source="https://github.com/JingyunLiang/SwinIR (v0.0 release)", max_tile=192),
    "hat": _spandrel_method(
        "hat", "HAT, ImageNet-pretrained", "regression transformer",
        {2: "hat_x2", 4: "hat_x4"}, plans={10: [4]}, source="https://github.com/XPixelGroup/HAT", max_tile=128),
    "hat_l": _spandrel_method(
        "hat_l", "HAT-L, ImageNet-pretrained", "regression transformer",
        {2: "hatl_x2", 4: "hatl_x4"}, plans={10: [4]}, source="https://github.com/XPixelGroup/HAT", max_tile=128),
    "dat": _spandrel_method(
        "dat", "DAT (DF2K)", "regression transformer",
        {2: "dat_x2", 4: "dat_x4"}, plans={10: [4]}, source="https://github.com/zhengchen1999/DAT", max_tile=128),
    "realesrnet": _spandrel_method(
        "realesrnet", "Real-ESRNet x4plus (no GAN loss)", "regression CNN",
        {4: "realesrnet_x4"}, plans={10: [4]}, source="https://github.com/xinntao/Real-ESRGAN", max_tile=256),
    "realesrgan": _spandrel_method(
        "realesrgan", "Real-ESRGAN x2plus / x4plus", "GAN",
        {2: "realesrgan_x2", 4: "realesrgan_x4"}, plans={10: [4]}, source="https://github.com/xinntao/Real-ESRGAN", max_tile=256),
    "realsr_df2k": _spandrel_method(
        "realsr_df2k", "Real-SR, DF2K model (Tencent, NTIRE 2020)", "GAN",
        {4: "realsr_df2k_x4"}, plans={10: [4]}, source="https://github.com/Tencent/Real-SR", max_tile=256),
    "realsr_dped": _spandrel_method(
        "realsr_dped", "Real-SR, DPED model, estimated camera blur kernels (Tencent, NTIRE 2020)", "GAN",
        {4: "realsr_dped_x4"}, plans={10: [4]}, source="https://github.com/Tencent/Real-SR", max_tile=256),
}


def build(name: str, device: str = "cpu", fp16: bool = False) -> Method:
    return REGISTRY[name](device, fp16)
