"""Recreate the sealed public replay inputs from seeds, without any checkpoints."""
import json
import sys
import tempfile
from itertools import chain
from pathlib import Path

import streams
from common import BATCHES, ROOT, SEEDS, hashes, initialization, write
from panel import jobs, lock, prepare_data
from switch import initial_cue

PROMPTS = ("first/challenge", "bound/challenge", "bound/compose",
           "extension/q", "extension/x", "alternate/challenge")


def materialize(where, cohort, seed):
    ref = ROOT / "provenance" / "expected" / cohort / str(seed)
    out = where / cohort / str(seed)
    plan = json.loads((ref / "run.json").read_bytes())
    assert plan["init"] == initialization(seed, "first") and plan["seed"] == seed
    assert len(plan["steps"]) == 197
    assert set(plan["steps"]).issubset({b + "-" + m for b, m in jobs()})
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as folder:
        src = Path(folder) / "data"
        prepare_data(seed, src, Path(folder))
        for name in ("course", "alternate", "later"):
            for field in ("pool", "feedback"):
                write(out / "learn" / name / field, (src / name / field).read_bytes())
        for field in ("x", "y"):
            write(out / "learn" / "course" / field, (src / "course" / field).read_bytes())
        for prompt in PROMPTS:
            write(out / "exam" / prompt, (src / prompt).read_bytes())
        a, b = (json.loads((src / n / "private.json").read_bytes()) for n in ("first", "machine"))
        key = bytes(chain(a["left"], a["right"], a["cue"], a["glyph"], b["u"], b["v"],
                          chain.from_iterable(a["held"]), [initial_cue(seed)]))
        write(out / "score" / "key", key)
        for name in ("run.json", "score/hashes.json"):
            write(out / name, (ref / name).read_bytes())


def check(root):
    expected = {}
    for line in (ROOT / "provenance" / "instances.sha256").read_text().splitlines():
        digest, path = line.split("  ", 1)
        assert path not in expected
        expected[path] = digest
    assert len(expected) == 680
    actual = {path: value[0] for path, value in hashes(root).items()}
    if actual != expected:
        raise ValueError("Generated inputs differ. Preserve existing copies and use a clean checkout.")
    print("Verified all 680 files against the 40 archived replay instances.")


def main():
    if not __debug__ or sys.argv[1:]:
        raise SystemExit("Run python3 scripts/rebuild_inputs.py with assertions enabled")
    streams.REF = ROOT / "tmp" / "engine"
    assert lock() == (ROOT / "cfg" / "panel.json").read_bytes()
    dest = ROOT / "instances"
    if dest.exists():
        check(dest)
        return
    (ROOT / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "tmp") as tmp:
        output = Path(tmp) / "instances"
        for cohort in BATCHES:
            for seed in SEEDS[cohort]:
                materialize(output, cohort, seed)
            print(cohort, len(SEEDS[cohort]), "seeds generated", flush=True)
        check(output)
        if dest.exists():
            raise FileExistsError(dest)
        output.rename(dest)


if __name__ == "__main__":
    main()
