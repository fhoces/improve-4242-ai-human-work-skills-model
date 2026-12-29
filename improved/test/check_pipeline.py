"""Pipeline checks added at the second check (29 December 2026). They test the steps that the self-tests do not reach:
the draw of each job instance from its own seed, the formula of R, and the value of a1 at P = 0.2 and 0.8, recomputed for
three instances by a different method (direct count of Err <= tau on a fine grid of a1, independent noise draws, linear
interpolation). No printed number of the paper is used here.
Usage: python3 -I test/check_pipeline.py <out folder> <settings.json>. Appends its lines to <out>/checks.txt; exits 1 on a failure."""
import csv, json, os, sys
import numpy as np

out, cfg = sys.argv[1], json.load(open(sys.argv[2]))
n, a2, tau, sig = cfg["n_skills"], cfg["a2"], cfg["tau"], cfg["sigma"]
rows = list(csv.DictReader(open(os.path.join(out, "instances_main.tsv")), delimiter="\t"))
res = []

# C1 each instance is its own draw: as many distinct difficulty draws as instances
pairs = {(r["mean_s1"], r["mean_s2"]) for r in rows}
res.append(("C1 one distinct difficulty draw per instance", f"{len(pairs)} distinct of {len(rows)}", len(pairs) == len(rows)))

# C2 R = 100 (a1 at 0.8 - a1 at 0.2) / a1 at 0.2, recomputed from the two columns
dev = max(abs(float(r["R_pct"]) - 100 * (float(r["a1_P80"]) - float(r["a1_P20"])) / float(r["a1_P20"])) for r in rows)
res.append(("C2 R recomputed from the a1 columns", f"largest gap {dev:.2e}", dev < 1e-3))


def zeta(E, u):  # scaled uniform noise, Section 2
    return 1 - (E + np.minimum(E, 1 - E) * u * sig)


worst_s, worst_a = 0.0, 0.0
for r in rows[:3]:
    k = int(r["seed"])
    s = np.random.default_rng(k).uniform(0, 1, 2 * n)
    s1, s2 = s[:n], s[n:]
    worst_s = max(worst_s, abs(s1.mean() - float(r["mean_s1"])), abs(s2.mean() - float(r["mean_s2"])))
    g = np.random.default_rng(555000 + k)
    N = 20000
    u1, u2 = g.uniform(-1, 1, (N, n)), g.uniform(-1, 1, (N, n))
    part2 = zeta(1 - (1 - a2) * s2, u2).sum(1)
    c = float(r["a1_P20"])
    grid = np.arange(c - 0.03, c + 0.05, 0.0002)
    P = np.array([np.mean((zeta(1 - (1 - a) * s1, u1).sum(1) + part2) / (2 * n) <= tau) for a in grid])
    P = np.maximum.accumulate(P)
    lo, hi = np.interp(0.2, P, grid), np.interp(0.8, P, grid)
    worst_a = max(worst_a, abs(lo - float(r["a1_P20"])), abs(hi - float(r["a1_P80"])))
res.append(("C3 instance draw recomputed from its seed (first 3 seeds)", f"largest gap in mean difficulty {worst_s:.2e}", worst_s < 1e-5))
res.append(("C4 a1 at P = 0.2 and 0.8 by direct count on a grid (first 3 seeds, 0.001)", f"largest gap {worst_a:.5f}", worst_a < 0.001))

lines = [f"{'passed' if ok else 'FAILED'}  {name}: {val}" for name, val, ok in res]
with open(os.path.join(out, "checks.txt"), "a") as f:
    f.write("\n".join(lines) + "\n")
print("\n".join(lines))
sys.exit(0 if all(ok for *_, ok in res) else 1)
