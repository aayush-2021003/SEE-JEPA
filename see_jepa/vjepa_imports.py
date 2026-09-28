"""Load model constructors from a separately installed official V-JEPA 2 checkout."""
from __future__ import annotations

import sys

from see_jepa.common import project_path


def _official_models():
    dependency = project_path("deps/vjepa2")
    if not (dependency / "app" / "vjepa_2_1" / "models").is_dir():
        raise FileNotFoundError(
            f"Official V-JEPA 2 source is missing at {dependency}. "
            "Clone it into deps/vjepa2 as described in README.md."
        )
    root = str(dependency)
    if root not in sys.path:
        sys.path.insert(0, root)
    from app.vjepa_2_1.models.vision_transformer import vit_giant_xformers
    from app.vjepa_2_1.models.predictor import vit_predictor

    return vit_giant_xformers, vit_predictor


def get_vit_giant_xformers_2_1():
    return _official_models()[0]


def get_vit_predictor_2_1():
    return _official_models()[1]
