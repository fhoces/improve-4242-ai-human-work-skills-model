"""Diagnostic after the miss (it does not change the level, and it does not find the authors' draw): the main-run
instances whose a1 at P = 0.2 lies within 4 percent of the printed start of the transition (Section 3.2, after Figure 1).
Usage: python3 -I test/diagnostic_location.py <out folder>. Writes <out>/diagnostic_location.txt."""
import csv, os, sys
import numpy as np
out = sys.argv[1]
START, WIDTH = 0.492, 0.513 - 0.492          # printed start and printed end minus start
rows = list(csv.DictReader(open(os.path.join(out, "instances_main.tsv")), delimiter="\t"))
v = lambda c, rs: np.array([float(r[c]) for r in rs])
near = [r for r in rows if abs(float(r["a1_P20"]) - START) <= 0.04 * START]
R, d = v("R_pct", near), v("diff", near)
dall = v("diff", rows)
lines = [
 "DIAGNOSTIC, after the miss (does not change the level): main-run instances whose a1 at P = 0.2 lies within 4 percent of the printed 0.492",
 f"  instances: {len(near)} of {len(rows)}; R median {np.median(R):.3f} (range {R.min():.3f} to {R.max():.3f}); width a1(0.8)-a1(0.2) median "
 f"{np.median(d):.4f}; mean decision-level difficulty median {np.median(v('mean_s1', near)):.3f}",
 f"  all instances: width median {np.median(dall):.4f}, max {dall.max():.4f}; instances with width >= {0.975 * WIDTH:.4f}: {int((dall >= 0.975 * WIDTH).sum())}",
 f"  correlation of width with mean decision-level difficulty: {np.corrcoef(dall, v('mean_s1', rows))[0, 1]:.2f}",
]
open(os.path.join(out, "diagnostic_location.txt"), "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
