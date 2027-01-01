"""Read-only checks for the editorial findings. No training or selection imports."""
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean
import csv

ROOT = Path(__file__).resolve().parents[1]
BATCH = ("main", "replica")
PRIMARY = "LongContrast@ScopeDelayed"
CONTEXTS = {"math":"", "switch":"Joint", "late":"JointLate"}
REPORT = (ROOT / "reports/FINDINGS.md").read_text()


def read(s):
    for h in BATCH:
        with (ROOT / s.format(h=h)).open(newline="") as f:
            for row in csv.DictReader(f):
                yield h, row


def rows(title):
    return [[s.replace("**", "").strip() for s in line.strip("|").split("|")]
            for line in REPORT.split(title, 1)[1].split("\n\n", 1)[0].splitlines()
            if line.startswith("| ")]


def named(task, method=PRIMARY):
    return method.replace("@", CONTEXTS[task])


def check_methods():
    raw = defaultdict(list)
    for h, r in read("reports/analysis/{h}/by_seed.csv"):
        if r["budget"] == "K":
            raw[h, r["method"]].append(r)
    totals = 0

    def verify(t, k, m, cell):
        nonlocal totals
        values = []
        for h in BATCH:
            block = [r for r in raw[h, named(t, m)] if r["task"] == t]
            if not block:
                assert t != "math" and m in ("Speed007", "Locked-Trace") and cell == "—"
                continue
            assert len(block) == len({x["seed"] for x in block}) == 20
            values.append(mean(float(x[k]) for x in block) * 100)
        if values:
            for v, text in zip(values, cell.split(" / ")):
                assert abs(v - float(text)) < .0050000001, (t, k, m, cell, v)
                totals += 1
            assert len(cell.split(" / ")) == 2

    methods = [PRIMARY, "LongContrast@ScopePost", "LongContrast@ScopeQuick",
               "LongContrast@Free", "Locked-Trace", "Speed007", "Tf" + PRIMARY,
               "TfPrior" + PRIMARY, "TfPriorLongContrast@Free"]
    columns = [("math", "L"), ("math", "X"), ("switch", "new_Mixed"),
               ("late", "new_Mixed"), ("math", "R"), ("math", "CL")]
    main = rows("| 方法 | 连续")
    assert len(main) == len(methods)
    for row, m in zip(main, methods):
        assert len(row) == 7
        for (t, k), text in zip(columns, row[1:]):
            verify(t, k, m, text)
    others = [PRIMARY, "Long@ScopeDelayed", "LongContrast@Delayed", "LongLocal@ScopeDelayed"]
    effects = rows("| 在主模型上")
    assert len(effects) == len(others)
    for row, m in zip(effects, others):
        assert len(row) == 4
        for (t, k), text in zip(columns[2:5], row[1:]):
            verify(t, k, m, text)
    assert totals == 124
    print(totals, "displayed seed means match across both batches")


def check_decisions():
    decisions = defaultdict(dict)
    for h, r in read("reports/analysis/{h}/comparisons.csv"):
        if r["budget"] == "K":
            tag = (r["group"], r["task"], r["metric"], r["baseline"])
            assert h not in decisions[tag]
            decisions[tag][h] = r["decision"]
            if r["metric"] == "B_mse" and r["baseline"] == "vote-Post":
                assert float(r["primary"]) > float(r["comparison"])
                assert r["decision"] == ("below" if h == "main" else "open")
    assert all(set(x) == set(BATCH) for x in decisions.values())
    passed = [k for k, v in decisions.items() if set(v.values()) == {"pass"}]
    expected = {"parity":(7,24), "superiority":(4,24), "history":(4,11),
                "protection":(17,27), "separation":(4,9), "own_history":(1,15),
                "shared_memory":(21,24), "forecast":(0,9), "terminal":(0,30)}
    for group, (n, d) in expected.items():
        assert sum(k[0] == group for k in decisions) == d
        assert sum(k[0] == group for k in passed) == n
    assert all(k[2] == "new_Mixed" and k[3].endswith("Free") for k in passed if k[0] == "superiority")
    assert not any(k[2] == "X" for k in passed if k[0] == "parity")
    assert len(decisions) == 173
    print(len(decisions), "paired decisions, per-family intersections and signs verified")

    contrast = {(r["seed"], r["task"], r["round"]):r
                for h, r in read("review/dissection/{h}/contrasts.csv")
                if r["method"] == named(r["task"])}
    assert len(contrast) == 480 and sum(int(r["prior"]) > 0 for r in contrast.values()) == 360
    cases = rows("| 个体 | 第 232")
    assert len(cases) == 2
    for (s, x, y, future, new, old), loss in zip(cases, (-1, 0)):
        r = contrast[s, "late", "1"]
        for cell, var in [(x, "late_score"), (y, "forecast"), (future, "b_actual")]:
            assert abs(float(cell.replace("−", "-")) - float(r[var])) <= .0005
        assert float(r["chosen_minus_flip_old_L"]) == loss
        assert float(r["terminal_flipped"]) == 1 and float(r["terminal_value"]) == 0
    control = []
    for h, r in read("review/sets/{h}/outcomes.csv"):
        if r["kind"] == "flip" and r["budget"] == "K":
            item = contrast[r["seed"], r["task"], r["round"]]
            assert (r["revised"] == "1") == (item["post"] != item["chosen"])
            assert abs(float(r["diff"]) - float(item["terminal_value"]) + float(item["terminal_flipped"])) < 1e-10
            control.append(r)
    changed = [r for r in control if r["revised"] == "1"]
    tied = [r for r in control if float(r["diff"]) == 0]
    assert (len(control), len(changed), len(tied)) == (480, 43, 311)
    assert sum(float(r["diff"]) > 0 for r in changed) == 5
    assert sum(float(r["diff"]) < 0 for r in changed) == 4
    for col, counts, neq in [("all", (9,26,6,2), 43), ("all_with_R", (10,16,9,8), 147)]:
        assert Counter(r[col] for r in changed) == dict(zip(("gain","same","loss","mixed"), counts))
        assert sum(r[col] != "same" for r in tied) == neq
    item, = [r for r in changed if (r["seed"], r["task"], r["round"]) == ("600969726", "math", "3")]
    assert (round(144 * float(item["diff"])), int(item["R_gain"]), int(item["R_loss"])) == (69,9,17)
    print("All decision joins, two reversal examples and exact coverage counts match")


def check_extra():
    first = [r for _, r in read("review/first/{h}/by_seed.csv")
             if r["method"] == named("math") and r["budget"] == "K"]
    assert len(first) == 80
    assert [sum(int(r[k]) for r in first) for k in ("count","wrong","match","edge09")] == [12160,325,325,325]
    assert len({r["seed"] for r in first if int(r["wrong"])}) == 5
    streaks = [r for h, r in read("review/domain/original/{h}/streaks.csv")]
    assert len(streaks) == 40
    assert [sum(int(r[k]) > 0 for r in streaks) for k in ("initial","yes","drop","final","not_covered")] == [21,38,29,34,0]
    checks = [r for h, r in read("review/remeter/{h}/individual.csv")]
    assert len(checks) == 1440
    assert [sum(int(r[k]) == 0 for r in checks) for k in ("earlier","decisions","same_tail","same_prediction")] == [0,0,1390,688]
    print("First errors, end-of-training stability and repeated hardware budgets verified")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("checks require Python assertions")
    check_methods()
    check_decisions()
    check_extra()
