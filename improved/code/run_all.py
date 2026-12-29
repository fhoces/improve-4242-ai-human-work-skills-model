"""Run everything: self-tests, the main run (Figure 1 example, sigma = 0.1), the variants named in advance, the summaries.

Usage: python3 -I code/run_all.py <inputs folder> [<out folder>]
The inputs folder must hold settings.json (the frozen choices). Results go to <out folder> (default: ../out next to code/).
"""
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import model as M  # noqa: E402


def instance(seed, cfg, structure, k=None):
    """Job instance of seed: 2n difficulties Unif[0,1] (first n decision level), then tasks if the structure is random."""
    n = cfg["n_skills"]
    rng = np.random.default_rng(seed)
    s = rng.uniform(size=2 * n)
    tasks = None
    if structure == "random_tasks":
        tasks = [list(rng.choice(n, size=k, replace=False)) for _ in range(cfg["m_tasks"])]
    elif structure != "balanced":
        raise ValueError(structure)
    return s[:n], s[n:], M.skill_weights(n, tasks)


def one(seed, cfg, noise, structure, k, N):
    n, a2, tau, sig = cfg["n_skills"], cfg["a2"], cfg["tau"], cfg["sigma"]
    s1, s2, w = instance(seed, cfg, structure, k)
    r = np.random.default_rng(cfg["noise_seed_offset"] + seed)
    U1, U2 = r.uniform(size=(N, n)), r.uniform(size=(N, n))
    astar = M.critical_a1(a2, s1, s2, U1, U2, sig, sig, noise, w, tau)
    q_lo, q_hi = cfg["quantiles"]
    lo, hi = M.a1_at(q_lo, astar), M.a1_at(q_hi, astar)
    a1c, g1 = M.theorem_band(a2, s1, s2, w, sig, sig, tau, cfg["theta"])
    return {"seed": seed, "mean_s1": float(s1.mean()), "mean_s2": float(s2.mean()), "a1_P20": lo, "a1_P80": hi,
            "diff": hi - lo, "R_pct": 100.0 * (hi - lo) / lo, "a1c": a1c, "gamma1": g1,
            "thm_ok": int(lo >= a1c - g1 and hi <= a1c + g1)}


def run_set(cfg, noise, structure, k, seeds, N, path, label):
    rows = []
    t0 = time.time()
    for sd in range(seeds[0], seeds[1] + 1):
        rows.append(one(sd, cfg, noise, structure, k, N))
        if sd % 50 == 0:
            print(f"  {label}: seed {sd} done, {time.time() - t0:.0f} s", flush=True)
    keys = list(rows[0].keys())
    with open(path, "w") as f:
        f.write("\t".join(keys) + "\n")
        for r in rows:
            f.write("\t".join(f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c]) for c in keys) + "\n")
    return rows


def summarize(rows, label):
    out = [f"[{label}] instances: {len(rows)}"]
    for c in ("R_pct", "a1_P20", "a1_P80", "diff"):
        v = np.array([r[c] for r in rows])
        p5, p25, med, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
        half = len(v) // 2
        out.append(f"  {c}: median {med:.4f}; p5 {p5:.4f}, p25 {p25:.4f}, p75 {p75:.4f}, p95 {p95:.4f}; "
                   f"medians of the two halves of the seeds {np.median(v[:half]):.4f} and {np.median(v[half:]):.4f}")
    out.append(f"  Theorem 3.2 band held in {sum(r['thm_ok'] for r in rows)} of {len(rows)} instances")
    return out


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: python3 -I code/run_all.py <inputs folder> [<out folder>]")
    inp = os.path.abspath(sys.argv[1])
    sp = os.path.join(inp, "settings.json")
    if not os.path.exists(sp):
        sys.exit(f"missing input: settings.json in {inp}")
    cfg = json.load(open(sp))
    out = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else os.path.join(os.path.dirname(HERE), "out")
    os.makedirs(out, exist_ok=True)

    t = subprocess.run([sys.executable, "-I", os.path.join(HERE, "selftest.py"), os.path.join(HERE, "model.py"), sp],
                       capture_output=True, text=True)
    open(os.path.join(out, "selftest.txt"), "w").write(t.stdout)
    print(t.stdout)
    if t.returncode != 0:
        sys.exit("self-tests failed: no run")

    summ = []
    rows = run_set(cfg, cfg["noise"], cfg["structure"], None, cfg["seeds"], cfg["n_draws"],
                   os.path.join(out, "instances_main.tsv"), "main")
    summ += summarize(rows, "main: scaled noise, balanced job, sigma 0.1, seeds %d-%d, N %d" %
                      (cfg["seeds"][0], cfg["seeds"][1], cfg["n_draws"]))
    for name, v in cfg["variants"].items():
        vr = run_set(cfg, v["noise"], v["structure"], v.get("k"), cfg["variant_seeds"], cfg["variant_draws"],
                     os.path.join(out, f"instances_{name}.tsv"), name)
        summ += summarize(vr, f"{name}: {v} (diagnostic), seeds %d-%d, N %d" %
                          (cfg["variant_seeds"][0], cfg["variant_seeds"][1], cfg["variant_draws"]))
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(summ) + "\n")
    print("\n".join(summ))

    cmp_ = os.path.join(os.path.dirname(HERE), "test", "compare.py")
    if os.path.exists(cmp_):
        c = subprocess.run([sys.executable, "-I", cmp_, out], capture_output=True, text=True)
        print(c.stdout, c.stderr)
    chk = os.path.join(os.path.dirname(HERE), "test", "check_pipeline.py")
    if os.path.exists(chk):
        c = subprocess.run([sys.executable, "-I", chk, out, sp], capture_output=True, text=True)
        print(c.stdout, c.stderr)


if __name__ == "__main__":
    main()
