"""Isolated, trusted-local CPU checkpoint contract; not a formal format loader."""

import tempfile
from pathlib import Path

import torch

FORMAT = "cra-next-cpu/0.1"


def _binding(model, optimizer):
    kind = optimizer.__class__
    return {"model": model.configuration, "dtype": str(next(model.parameters()).dtype),
            "optimizer": f"{kind.__module__}.{kind.__qualname__}"}


def save(path: Path, model, optimizer, cursor: int, *, stream_id: str):
    if cursor < 0 or not stream_id:
        raise ValueError("checkpoint requires a nonnegative cursor and stream identity")
    payload = {"format": FORMAT, "binding": _binding(model, optimizer), "stream_id": stream_id,
               "model": model.state_dict(), "optimizer": optimizer.state_dict(),
               "cursor": cursor, "rng": torch.get_rng_state()}
    # Publish in the same filesystem without replacing or exposing a partial destination.
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        pending = Path(stage) / "payload.pt"
        torch.save(payload, pending)
        path.hardlink_to(pending)


def restore(path: Path, model, optimizer, *, stream_id: str) -> int:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if (payload.get("format") != FORMAT or payload.get("binding") != _binding(model, optimizer)
            or payload.get("stream_id") != stream_id):
        raise ValueError("checkpoint format, model, optimizer or stream binding mismatch")
    cursor = payload["cursor"]
    if type(cursor) is not int or cursor < 0:
        raise ValueError("invalid data cursor")
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    torch.set_rng_state(payload["rng"])
    return cursor
