"""Plant the errors P1 to P6 of log/frozen.txt in a copy of code/model.py and check that code/selftest.py fails on each.
Usage: python3 -I test/plant.py <working folder>"""
import os, subprocess, sys, tempfile, shutil
root = os.path.abspath(sys.argv[1])
src = open(os.path.join(root, "code", "model.py")).read()
plants = {
    "P1 wrong sign in the profile": ("return 1.0 - (1.0 - a) * s", "return 1.0 + (1.0 - a) * s"),
    "P2 ability scale off (a for 1 - a)": ("return 1.0 - (1.0 - a) * s", "return 1.0 - a * s"),
    "P3 noise not scaled, X not clipped": ("return E + np.minimum(E, 1.0 - E) * sigma * (2.0 * U - 1.0)", "return E + sigma * (2.0 * U - 1.0)"),
    "P4 success test reversed": ("return err <= tau", "return err >= tau"),
    "P5 h = max": ("return 0.5 * (z1 + z2)", "return np.maximum(z1, z2)"),
    "P6 no noise at the action level": ("U2, sigma2, noise)", "U2, 0.0, noise)"),
}
env = dict(os.environ)
lines, allcaught = [], True
for name, (old, new) in plants.items():
    assert src.count(old) >= 1, name
    d = tempfile.mkdtemp()
    open(os.path.join(d, "model.py"), "w").write(src.replace(old, new))
    r = subprocess.run([sys.executable, "-I", os.path.join(root, "code", "selftest.py"), os.path.join(d, "model.py"),
                        os.path.join(root, "inputs", "settings.json")], capture_output=True, text=True, env=env)
    failed = [l for l in r.stdout.splitlines() if l.startswith(("FAILED", "ERROR"))]
    caught = r.returncode != 0
    allcaught &= caught
    lines.append(f"{'caught' if caught else 'NOT CAUGHT'}  {name}: " + ("; ".join(f.split(':')[0] for f in failed) or "no failing test"))
    shutil.rmtree(d)
r = subprocess.run([sys.executable, "-I", os.path.join(root, "code", "selftest.py"), os.path.join(root, "code", "model.py"),
                    os.path.join(root, "inputs", "settings.json")], capture_output=True, text=True, env=env)
lines.append(f"{'clean model passes' if r.returncode == 0 else 'CLEAN MODEL FAILS'}")
print("\n".join(lines))
sys.exit(0 if allcaught and r.returncode == 0 else 1)
