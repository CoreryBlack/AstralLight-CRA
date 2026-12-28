"""Create the three formal-profile initializations on CPU without opening data."""

from __future__ import annotations

import hashlib
import io

import torch

from .config import ARMS, Profile, config_for
from .flashcra import FlashDecoder, make_model

FORMAL_VARIANTS = {"T0": "dense-sdpa-math", "L0": "dense-sdpa-math", "C0": "combined"}


@torch.no_grad()
def initial_models(seed: int) -> dict[str, FlashDecoder]:
    """Copy same-name, same-shape tensors from the T0 seed into both controls.

    The shared tensors include Q/K/V, output projections, norms and embedding.
    C0-only tensors and its narrower FFN keep their own frozen-initializer draws.
    The three models own separate parameter storage.
    """
    models = {}
    with torch.device("cpu"):
        for arm in ARMS:
            model = make_model(config_for(arm, Profile.PARAM_MATCHED), arm, FORMAL_VARIANTS[arm])
            model.float()
            model.initialize(seed)
            if arm != "T0":
                baseline = dict(models["T0"].named_parameters())
                for name, parameter in model.named_parameters():
                    source = baseline.get(name)
                    if source is not None and source.shape == parameter.shape:
                        parameter.copy_(source)
            models[arm] = model
    return models


def initial_weights_sha256(model: FlashDecoder) -> str:
    """Hash the Torch serialization; record the Torch build with the hash."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return hashlib.sha256(buffer.getbuffer()).hexdigest()
