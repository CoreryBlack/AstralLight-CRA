"""Pair a verified local replay checkpoint with the original seed's display codec."""
import argparse
import json
import tempfile
from pathlib import Path

from common import ROOT, command, sha
from data import data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("new_directory", type=Path)
    args = parser.parse_args()
    record = json.loads((args.run / "check.json").read_bytes())
    receipt = record["receipt"]
    seed = int(receipt["seed"])
    batch = receipt["batch"]
    if batch not in ("main", "replica") or receipt["same"] != 1:
        parser.error("Expected a verified main or replica replay")
    ref = ROOT / "provenance" / "expected" / batch / str(seed)
    key = receipt["budget"] + "-" + receipt["method"]
    task, _ = json.loads((ref / "run.json").read_bytes())["steps"][key]
    expected = json.loads((ref / "score/hashes.json").read_bytes())[key]
    model = (args.run / "fit/final.ckpt").read_bytes()
    if sha(model) != expected["fit"]["final.ckpt"]:
        parser.error("Checkpoint does not match the archived digest")
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp:
        base = Path(tmp) / "source"
        command(ROOT / "tmp/engine/prepare", seed, base)
        raw = json.loads((base / "first/private.json").read_bytes())
    codec = {k: raw[k] for k in ("cue", "left", "right", "glyph")}
    codec.update(checkpoint=sha(model), arithmetic_only=task == "math",
                 shared_alphabet=True, symbols=json.loads(data(seed)["design"])["code"])
    folder = args.new_directory
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "codec.json").write_text(json.dumps(codec, sort_keys=True) + "\n")
    (folder / "model.ckpt").write_bytes(model)


if __name__ == "__main__":
    main()
