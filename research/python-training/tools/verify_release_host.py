#!/usr/bin/env python3
"""Verify that the training host can consume the frozen release.

Checks the launch receipt, source identity, live environment identity, and that
the tokenized shards reproduce the frozen packed-stream identities. It does not
start training or allocate GPU state beyond the environment query.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from cra_training.data import PackedStream, Packing
from cra_training.formal_authorization import verify_launch
from cra_training.formal_driver import environment, source_sha256


def main() -> None:
    launch, launch_sha, data_gate = sys.argv[1], sys.argv[2], sys.argv[3]
    auth = verify_launch(Path(launch), launch_sha, "smoke10", Path(data_gate))
    plan = auth.protocol
    if source_sha256() != plan["source_sha256"]:
        raise SystemExit("runtime source differs from the frozen protocol")
    live = json.dumps(environment(), sort_keys=True)
    digest = hashlib.sha256(live.encode()).hexdigest()
    if digest != plan["environment_sha256"]:
        raise SystemExit("live GPU environment differs from the frozen protocol")
    result = {"status": "HOST_READY", "source_sha256": plan["source_sha256"],
              "environment_sha256": digest, "environment": json.loads(live)}
    ids: set[str] = set()
    for split, key in (("train", "train_stream_sha256"), ("validation", "validation_stream_sha256")):
        documents = auth.data.documents(split, ids)
        stream = PackedStream(documents, Packing(plan["context"], plan["microbatch"], plan["vocab"]),
                              plan["stream_seed"])
        if stream.input_sha256.hex() != plan[key]:
            raise SystemExit(f"{split} packed-stream identity differs from the frozen protocol")
        result[split] = {"documents": len(documents), "tokens": sum(map(len, documents)),
                         "input_sha256": plan[key]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
