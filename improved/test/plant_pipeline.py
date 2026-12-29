"""Planted errors added at the second check (29 December 2026). Each goes in a fresh copy; the self-tests or, when they pass,
the pipeline check on a short run (seeds 1 to 5, 20,000 draws, no variants) must catch it.
Usage: python3 -I test/plant_pipeline.py <working folder>. Writes <working folder>/out/planted_pipeline.txt; exits 1 if one is not caught."""
import json, os, shutil, subprocess, sys, tempfile
build = os.path.abspath(sys.argv[1]); chk = os.path.join(build, "test")
lines, allcaught = [], True
plants = {
 "A success from the action level only": ("code/model.py", "return skill_error(z1, z2) @ w", "return z2 @ w"),
 "B success at the skill level (worst skill) not the job level": ("code/model.py", "return skill_error(z1, z2) @ w", "return np.max(skill_error(z1, z2), axis=-1)"),
 "C a1 located too coarsely (bisection to 0.01)": ("code/model.py", "tol=1e-8", "tol=1e-2"),
 "D difficulties drawn once for all seeds": ("code/run_all.py", "rng = np.random.default_rng(seed)", "rng = np.random.default_rng(1)"),
 "E R divided by the upper value": ("code/run_all.py", '"R_pct": 100.0 * (hi - lo) / lo', '"R_pct": 100.0 * (hi - lo) / hi'),
}
mini = json.load(open(os.path.join(build, "inputs", "settings.json")))
mini.update({"seeds": [1, 5], "n_draws": 20000, "variants": {}})
for name, (f, old, new) in plants.items():
    d = tempfile.mkdtemp()
    for sub in ("code", "inputs", "test"):
        shutil.copytree(os.path.join(build, sub), os.path.join(d, sub), ignore=shutil.ignore_patterns("__pycache__"))
    p = os.path.join(d, f); src = open(p).read(); assert src.count(old) == 1, name
    open(p, "w").write(src.replace(old, new))
    json.dump(mini, open(os.path.join(d, "inputs", "settings.json"), "w"))
    st = subprocess.run([sys.executable, "-I", os.path.join(d, "code", "selftest.py"), os.path.join(d, "code", "model.py"),
                         os.path.join(d, "inputs", "settings.json")], capture_output=True, text=True)
    st_f = [l.split(":")[0] for l in st.stdout.splitlines() if l.startswith(("FAILED", "ERROR"))]
    pl = "not run (self-tests stop the run)"
    if st.returncode == 0:
        subprocess.run([sys.executable, "-I", os.path.join(d, "code", "run_all.py"), os.path.join(d, "inputs"), os.path.join(d, "out")],
                       capture_output=True, text=True)
        c = subprocess.run([sys.executable, "-I", os.path.join(chk, "check_pipeline.py"), os.path.join(d, "out"),
                            os.path.join(d, "inputs", "settings.json")], capture_output=True, text=True)
        pl = "; ".join(l.split(":")[0] for l in c.stdout.splitlines() if l.startswith("FAILED")) or "NOTHING FAILED"
    caught = st.returncode != 0 or pl != "NOTHING FAILED"
    allcaught &= caught
    lines.append(f"{'caught' if caught else 'NOT CAUGHT'}  {name}: self-tests: {'; '.join(st_f) or 'all passed'}; pipeline check: {pl}")
    print(lines[-1], flush=True)
    shutil.rmtree(d)
os.makedirs(os.path.join(build, "out"), exist_ok=True)
open(os.path.join(build, "out", "planted_pipeline.txt"), "w").write("\n".join(lines) + "\n")
sys.exit(0 if allcaught else 1)
