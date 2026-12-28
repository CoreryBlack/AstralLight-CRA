#!/usr/bin/env python3
"""Evaluate a saved formal checkpoint on the released development split."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from cra_training.config import Profile, config_for
from cra_training.data import Packing
from cra_training.flashcra import make_model
from cra_training.formal_data_gate import verify_handoff
from cra_training.formal_driver import evaluate
from cra_training.formal_model import FORMAL_VARIANTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--data-gate", type=Path, required=True)
    parser.add_argument("--data-gate-sha256", required=True)
    args = parser.parse_args()
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    data = verify_handoff(args.data_gate, args.data_gate_sha256, vocab=8192, context=1024)
    model = make_model(config_for(args.arm, Profile.PARAM_MATCHED), args.arm, FORMAL_VARIANTS[args.arm])
    model.load_state_dict(payload["training_state"]["model"], strict=True)
    model.cuda().eval()
    result = evaluate(model, data.documents("validation"), Packing(1024, 8, 8192), 20261202, math.inf)
    print(json.dumps({"arm": args.arm, "step": payload["progress"]["step"], **result}, indent=2))


if __name__ == "__main__":
    main()
