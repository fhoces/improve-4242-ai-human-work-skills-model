"""Compare the run with the printed numbers (Section 3.2, after Figure 1), under the rule frozen in log/frozen.txt.
Usage: python3 -I test/compare.py <out folder>. Writes <out>/checks.txt."""
import csv
import os
import sys

import numpy as np

out = sys.argv[1]
# printed (paraphrased): with sigma = 0.1, P goes from 0.2 to 0.8 when a1 rises by 4.3 percent, 0.492 to 0.513
TARGETS = {"R_pct": (4.3, 1), "a1_P20": (0.492, 3), "a1_P80": (0.513, 3)}


def rule(x, target, decimals):
    band = abs(x - target) <= 0.04 * abs(target) and np.sign(x) == np.sign(target)
    rounds = round(x, decimals) == round(target, decimals)
    return band, rounds, band and rounds


def load(name):
    p = os.path.join(out, f"instances_{name}.tsv")
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return list(csv.DictReader(f, delimiter="\t"))


lines = []
for name in ("main", "V1", "V2", "V3"):
    rows = load(name)
    if rows is None:
        continue
    tag = "DECIDES" if name == "main" else "diagnostic"
    for col, (target, dec) in TARGETS.items():
        v = np.array([float(r[col]) for r in rows])
        med = float(np.median(v))
        band, rounds, ok = rule(med, target, dec)
        share = np.mean([rule(x, target, dec)[2] for x in v])
        kind = "decisive" if col == "R_pct" else "side"
        lines.append(f"{'passed' if ok else 'FAILED'}  [{name}, {tag}, {kind}] {col}: median {med:.4f} vs printed {target} "
                     f"(band {'yes' if band else 'no'}, rounds {'yes' if rounds else 'no'}); "
                     f"instances passing on their own: {share * 100:.1f} percent of {len(v)}")
for f in ("selftest.txt",):
    p = os.path.join(out, f)
    if os.path.exists(p):
        lines += [l for l in open(p).read().splitlines() if l]
p = os.path.join(out, "planted.txt")
if os.path.exists(p):
    lines += ["planted error " + l for l in open(p).read().splitlines() if l]
open(os.path.join(out, "checks.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
