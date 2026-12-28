"""Audit the Rust probe JSONL and print per-setting accuracy and time."""
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent


def rows(name, expected):
    records = [json.loads(line) for line in (root / name).read_text().splitlines()]
    assert len(records) == expected
    return records


sweep = rows("sweep.jsonl", 288)
assert len({(x["task"], x["mode"], x["width"], x["seed"], x["updates"]) for x in sweep}) == 288
for width in [4, 8, 12, 16]:
    for updates in [32, 64, 96, 128]:
        group = [x for x in sweep if (x["task"], x["mode"], x["width"], x["updates"])
                 == ("holdout", "Factored", width, updates)]
        assert {x["seed"] for x in group} == {11, 23, 42}
        minimum = min(d["correct"] / d["total"] for x in group for d in x["dev"])
        print(f"sweep w{width} u{updates} worst accuracy {minimum:.2%}")

groups = defaultdict(list)
for x in rows("verify.jsonl", 27):
    groups[x["task"], x["width"], x["mode"]].append(x)
    p1 = x["task"] == "p1"
    assert x["updates"] == (32 if p1 else {8: 96, 12: 64}[x["width"]])
    assert x["batch"] == 32 and x["lr"] == 0.02
    assert [d["total"] for d in x["dev"]] == ([2592] if p1 else [192, 576, 1728, 5184])
    for d in x["dev"]:
        if x["mode"] == "Factored":
            assert d["correct"] == d["total"] and d["all_correct_worlds"] == d["worlds"]
        if x["mode"] != "Full":
            assert d["max_abs_diff"] < 1e-8

print("task width mode params | mean accuracy per hop | median ms train, last hop, folded last hop")
for key, group in sorted(groups.items()):
    assert len(group) == 3 and {x["seed"] for x in group} == {101, 211, 307}
    accuracy = [sum(d["correct"] / d["total"] for d in hop) / 3
                for hop in zip(*(x["dev"] for x in group))]
    final = [x["dev"][-1] for x in group]
    times = [median(x["train_ms"] for x in group), median(d["inference_ms"] for d in final)]
    if key[-1] != "Full":
        times.append(median(d["compiled_ms"] for d in final))
    print(*key, group[0]["params"], "|", *(f"{a:.2%}" for a in accuracy),
          "|", *(f"{t:.3f}" for t in times))

replay = rows("replay.jsonl", 16)
for name in ["fresh", "uniform_distractors"]:
    for greedy in [False, True]:
        group = [x for x in replay if x["task"] == name and x["greedy"] == greedy]
        assert [x["hops"] for x in group] == [1, 2, 3, 4]
        assert sum(x["total"] for x in group) == 7680
        correct = sum(x["correct"] for x in group)
        print(name, "greedy" if greedy else "soft", correct, "/ 7680")
        if greedy:
            assert correct == 7680
