"""Fetch third-party SR checkpoints from their authors' official release pages.

    python -m satsr.weights                # everything below
    python -m satsr.weights swinir_m_x4    # one file

Each file's SHA-256 is printed and written to satsr/weights.lock.json the
first time, and checked against it afterwards.
"""

import hashlib
import json
import sys

import requests

from . import protocol

LOCK = protocol.REPO_ROOT / "satsr" / "weights.lock.json"
GH_SWINIR = "https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/"
GH_RESRGAN = "https://github.com/xinntao/Real-ESRGAN/releases/download/"
GDRIVE = "https://drive.usercontent.google.com/download?export=download&confirm=t&id="

# name: (url, file under weights/, licence)
WEIGHTS = {
    "swinir_m_x2": (GH_SWINIR + "001_classicalSR_DF2K_s64w8_SwinIR-M_x2.pth", "swinir/SwinIR-M_x2.pth", "Apache-2.0"),
    "swinir_m_x4": (GH_SWINIR + "001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth", "swinir/SwinIR-M_x4.pth", "Apache-2.0"),
    "swinir_m_x8": (GH_SWINIR + "001_classicalSR_DF2K_s64w8_SwinIR-M_x8.pth", "swinir/SwinIR-M_x8.pth", "Apache-2.0"),
    "swinir_real_x4_psnr": (GH_SWINIR + "003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_PSNR.pth",
                            "swinir/SwinIR-M_real_x4_PSNR.pth", "Apache-2.0"),
    "realesrnet_x4": (GH_RESRGAN + "v0.1.1/RealESRNet_x4plus.pth", "realesrgan/RealESRNet_x4plus.pth", "BSD-3-Clause"),
    "realesrgan_x4": (GH_RESRGAN + "v0.1.0/RealESRGAN_x4plus.pth", "realesrgan/RealESRGAN_x4plus.pth", "BSD-3-Clause"),
    "hat_x4": (GDRIVE + "1cxls85ZE7kalhNy47eBJI_L_Lwf9hxRI", "hat/HAT_SRx4_ImageNet-pretrain.pth", "Apache-2.0"),
    # File ids below are from the authors' own Google Drive folders, linked from their READMEs.
    "hat_x2": (GDRIVE + "11WDyK4MMcRapHs_aKJKHaYAFsb29SoCw", "hat/HAT_SRx2_ImageNet-pretrain.pth", "Apache-2.0"),
    "hatl_x2": (GDRIVE + "16xtMezHvckdWEuSiOxcO-dgOlsI0rEUg", "hat/HAT-L_SRx2_ImageNet-pretrain.pth", "Apache-2.0"),
    "hatl_x4": (GDRIVE + "1uefIctjoNE3Tg6GTzelesTTshVogQdUf", "hat/HAT-L_SRx4_ImageNet-pretrain.pth", "Apache-2.0"),
    "dat_x2": (GDRIVE + "1AYfLMnIqSlOJyOGabaRI48TEJh440fsN", "dat/DAT_x2.pth", "Apache-2.0"),
    "dat_x4": (GDRIVE + "1pEhXmg--IWHaZOwHUFdh7TEJqt2qeuYg", "dat/DAT_x4.pth", "Apache-2.0"),
    "liif_rdn": ("https://www.dropbox.com/s/mzha6ll9kb9bwy0/rdn-liif.pth?dl=1", "liif/rdn-liif.pth", "BSD-3-Clause"),
    "realesrgan_x2": (GH_RESRGAN + "v0.2.1/RealESRGAN_x2plus.pth", "realesrgan/RealESRGAN_x2plus.pth", "BSD-3-Clause"),
    # Tencent Real-SR (Ji et al., CVPRW 2020; NTIRE 2020 real-world SR winner), ESRGAN architecture.
    # DF2K: trained with bicubic downsampling plus injected real noise; DPED: with blur kernels
    # estimated from real phone-camera images (KernelGAN) plus injected noise.
    "realsr_df2k_x4": (GDRIVE + "1pWGfSw-UxOkrtbh14GeLQgYnMLdLguOF", "realsr/RealSR_DF2K.pth", "Apache-2.0"),
    "realsr_dped_x4": (GDRIVE + "1zZIuQSepFlupV103AatoP-JSJpwJFS19", "realsr/RealSR_DPED.pth", "Apache-2.0"),
}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def path_of(name: str):
    return protocol.WEIGHTS_DIR / WEIGHTS[name][1]


def fetch(name: str) -> None:
    url, rel, _ = WEIGHTS[name]
    dst = protocol.WEIGHTS_DIR / rel
    lock = json.loads(LOCK.read_text()) if LOCK.exists() else {}
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        with requests.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()
            if "text/html" in r.headers.get("content-type", ""):
                raise RuntimeError(f"{name}: got an HTML page instead of a checkpoint from {url}")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(1 << 20):
                    f.write(chunk)
        tmp.rename(dst)
    digest = sha256(dst)
    if name in lock and lock[name]["sha256"] != digest:
        raise RuntimeError(f"{name}: SHA-256 {digest} does not match the lock file")
    lock[name] = {"url": url, "file": rel, "sha256": digest, "bytes": dst.stat().st_size, "licence": WEIGHTS[name][2]}
    LOCK.write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n")
    print(f"{name}: {dst.stat().st_size / 1e6:.1f} MB  sha256 {digest}")


if __name__ == "__main__":
    for n in sys.argv[1:] or list(WEIGHTS):
        fetch(n)
