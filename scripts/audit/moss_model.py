"""MOSS (Chenu 2026, arXiv 2612.24898): building outlines at 0.6 m straight from a season of 10 m Sentinel-2 images.

Its code and weights are not part of this repository and must not be: their licence ("Don't Be Evil" 1.0) forbids military,
intelligence and surveillance uses and passes that on to everything made with them. This file only knows how to use a copy
placed in data/moss/ (code/ at the commit in COMMIT, and MOSS-Lite_USBuildings.ckpt).
"""
import collections
import fractions
import pickle
import sys
import types
from pathlib import Path

import numpy as np
import torch

HOME = Path(__file__).resolve().parents[2] / "data" / "moss"
MEAN = np.array([1247.92, 1439.05, 1440.60, 1825.06, 2723.10, 3050.88, 3164.20, 3213.88, 2199.77, 1558.79], np.float32)      # B02..B12, its training data
STD = np.array([1602.27, 1532.32, 1575.13, 1499.59, 1293.61, 1264.35, 1337.91, 1213.01, 874.28, 820.14], np.float32)
ORDER = [0, 1, 2, 4, 5, 6, 3, 7, 8, 9]                       # ours: b10 (B02 B03 B04 B08) then b20 (B05 B06 B07 B8A B11 B12)
SIDE, FINE = 60, 1000                                        # one tile: 60 pixels of 10 m in, 1000 of 0.6 m out


class Inert:
    """Stands in for every object in the weight file that is not a plain tensor or container."""
    def __init__(self, *a, **k): pass
    def __call__(self, *a, **k): return Inert()
    def __setstate__(self, s): pass
    def __setitem__(self, *a): pass
    def append(self, *a): pass
    def extend(self, *a): pass
    def update(self, *a): pass


class Careful(pickle.Unpickler):
    """A weight file is a program: loading one can run anything. This reader knows tensors and containers and nothing else."""
    PLAIN = {("collections", "OrderedDict"): collections.OrderedDict, ("collections", "defaultdict"): collections.defaultdict, ("fractions", "Fraction"): fractions.Fraction,
             ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2, ("torch._utils", "_rebuild_parameter"): torch._utils._rebuild_parameter,
             ("torch", "FloatStorage"): torch.FloatStorage, ("torch", "LongStorage"): torch.LongStorage,
             **{(m, n): t for m in ("builtins", "__builtin__") for n, t in (("dict", dict), ("list", list), ("set", set), ("long", int), ("int", int))}}

    def find_class(self, module, name):
        return self.PLAIN.get((module, name), Inert)


def load(device="cpu") -> torch.nn.Module:
    reader = types.SimpleNamespace(Unpickler=Careful, load=lambda f, **k: Careful(f, **k).load(), __name__="careful")
    state = torch.load(HOME / "MOSS-Lite_USBuildings.ckpt", map_location="cpu", pickle_module=reader, weights_only=False)["state_dict"]
    sys.path.insert(0, str(HOME / "code"))
    from super_resolved_prediction.models.moss.components.heads import ProgressiveUpsampleHead
    from super_resolved_prediction.models.moss.components.moss import MOSS
    from super_resolved_prediction.models.moss.components.utae_model import UTAEModel
    encoder = MOSS(input_dim=10, input_width=128, input_repetitions=2, fine_width=128, fine_repetitions=2, utae_encoder_widths=[128, 128],
                   utae_encoder_repetitions=[2, 2], utae_decoder_widths=[128, 128], utae_decoder_repetitions=[2, 2], fine_scale=2.0)
    widths = [v.shape[0] for k, v in sorted(state.items()) if "seg_head.last_refine" in k and k.endswith("weight") and v.dim() == 4]
    model = UTAEModel(encoder, ProgressiveUpsampleHead(128, 1, last_refine_hidden_dim=widths))
    model.load_state_dict({k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")})
    return model.eval().to(device)
