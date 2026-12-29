"""Tests T1 to T7 of log/frozen.txt, run on a model file given by path (so that a copy with a planted error can be tested).

Usage: python3 -I selftest.py <path to model.py> [settings.json]
Prints one line per test and exits 1 when any test fails. No printed result of the paper is used here.
"""
import importlib.util
import json
import sys

import numpy as np


def load(path):
    spec = importlib.util.spec_from_file_location("model_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run(M, cfg):
    n, a2, tau, sig = cfg["n_skills"], cfg["a2"], cfg["tau"], cfg["sigma"]
    s2sig = sig
    rng = np.random.default_rng(987654)            # test instance, not one of the run's seeds
    s = rng.uniform(size=2 * n)
    s1, s2 = s[:n], s[n:]
    w = M.skill_weights(n)
    res = []

    # T1 hand values
    E = M.profile_mean(0.5, 0.4)
    X_hi = M.perform(np.array(E), np.array(1.0), sig, "scaled")
    ok = abs(E - 0.7) < 1e-12 and abs((X_hi - E) - 0.3 * sig) < 1e-12
    res.append(("T1 hand values E(0.5;0.4)=0.7, half-width 0.3 sigma", f"{float(E):.6f}, {float(X_hi - E):.6f}", ok))

    # T2 range of X
    grid = np.linspace(0, 1, 101)
    U = np.random.default_rng(1).uniform(size=(2000, grid.size))
    U[0, :], U[1, :] = 0.0, 1.0 - 1e-15
    bad = 0
    for a in (0.0, 0.5, 1.0):
        for sg in (0.1, 1.0):
            X = M.perform(M.profile_mean(grid, a)[None, :] * np.ones((2000, 1)), U, sg, cfg["noise"])
            bad += int(np.sum((X < 0) | (X > 1)))
    res.append(("T2 every X in [0, 1]", f"{bad} values outside", bad == 0))

    # common draws for T3 to T7
    N = 40000
    r = np.random.default_rng(2)
    U1, U2 = r.uniform(size=(N, n)), r.uniform(size=(N, n))
    a1 = 0.55
    err = M.job_error(a1, a2, s1, s2, U1, U2, sig, s2sig, cfg["noise"], w)
    mean_an = M.err_avg(a1, a2, s1, s2, w)
    se = err.std() / np.sqrt(N)
    res.append(("T3 mean of Err = analytic Erravg (4 SE)", f"{err.mean():.6f} vs {mean_an:.6f}", abs(err.mean() - mean_an) < 4 * se))

    var_an = M.err_var_scaled(a1, a2, s1, s2, w, sig, sig)
    res.append(("T4 variance of Err = analytic (5 pct)", f"{err.var():.3e} vs {var_an:.3e}", abs(err.var() / var_an - 1) < 0.05))

    astar = M.critical_a1(a2, s1, s2, U1, U2, sig, s2sig, cfg["noise"], w, tau)
    a1c, g1 = M.theorem_band(a2, s1, s2, w, sig, sig, tau, 0.2)
    r2 = np.random.default_rng(3)
    V1, V2 = r2.uniform(size=(N, n)), r2.uniform(size=(N, n))
    worst = 0.0
    pairs = []
    for x in (a1c - 0.01, a1c, a1c + 0.01):
        p_q = float(M.success_prob(x, astar)[0])
        p_d = float(np.mean(M.success(M.job_error(x, a2, s1, s2, V1, V2, sig, s2sig, cfg["noise"], w), tau)))
        sd = np.sqrt(max(p_q * (1 - p_q), 1e-4) * 2 / N)
        worst = max(worst, abs(p_q - p_d) / sd)
        pairs.append(f"{p_q:.4f}/{p_d:.4f}")
    res.append(("T5 P by critical a1 = direct count (4 SE)", ", ".join(pairs), worst < 4))

    xs = np.linspace(0, 1, 201)
    P = M.success_prob(xs, astar)
    p_ind = np.array([np.mean(M.success(M.job_error(x, a2, s1, s2, V1[:5000], V2[:5000], sig, s2sig, cfg["noise"], w), tau))
                      for x in xs[::20]])
    ok6 = bool(np.all((P >= 0) & (P <= 1)) and np.all(np.diff(P) >= 0) and np.all(np.diff(p_ind) >= -0.02)
               and p_ind[-1] > p_ind[0])
    res.append(("T6 P in [0, 1] and rising in a1 (direct count too)", f"P(0)={p_ind[0]:.3f}, P(1)={p_ind[-1]:.3f}", ok6))

    lo_q, hi_q = M.a1_at(0.2, astar), M.a1_at(0.8, astar)
    ok7 = lo_q >= a1c - g1 and hi_q <= a1c + g1 and lo_q <= hi_q
    res.append(("T7 Theorem 3.2 band holds (theta 0.2)", f"[{lo_q:.4f}, {hi_q:.4f}] inside [{a1c - g1:.4f}, {a1c + g1:.4f}]", ok7))
    return res


def main():
    model_path = sys.argv[1]
    cfg = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {"n_skills": 20, "a2": 0.4, "tau": 0.25, "sigma": 0.1,
                                                                    "noise": "scaled"}
    M = load(model_path)
    try:
        res = run(M, cfg)
    except Exception as e:  # a planted error may also break the code
        print(f"ERROR {type(e).__name__}: {e}")
        sys.exit(1)
    for name, val, ok in res:
        print(f"{'passed' if ok else 'FAILED'}  {name}: {val}")
    sys.exit(0 if all(ok for _, _, ok in res) else 1)


if __name__ == "__main__":
    main()
