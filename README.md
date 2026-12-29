# Improvement of "A Mathematical Framework for AI-Human Integration in Work" (Celis, Huang and Vishnoi)

ICML 2025 (PMLR volume 267); also arXiv 2505.23432, version 2.

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the paper
by the census project, for the model of Section 2 and the example of Figure 1 that illustrates the main theorem (Theorem 3.2). It runs the example
with the printed settings on 200 job instances of our own, because the paper does not print its draw of the task difficulties. Everything is in
`improved/`. It holds none of the authors' materials and no input data.

## Where to get the original materials

- **The paper**: https://proceedings.mlr.press/v267/celis25a.html (ICML 2025) and https://arxiv.org/abs/2505.23432v2. The authors published no code
  and no data for it. Section 2 of the report lists the places searched.
- **Inputs**: none. The model runs from the settings printed in the paper, written in `improved/inputs/settings.json` with the choices the paper
  leaves open.

## Running

Python 3 with numpy and scipy. From `improved/`:

    python3 code/run_all.py inputs          # self-tests, main run, variants, checks (about 5 minutes on two cores)
    python3 test/plant.py .                 # six planted errors in the model, each caught by the self-tests
    python3 test/plant_pipeline.py .        # five more planted errors on a short run (about 30 seconds)
    python3 test/diagnostic_location.py out # the diagnostic after the miss

Results go to `improved/out/`: `summary.txt` (medians and spreads), `checks.txt` (every check with its pair of numbers), `instances_*.tsv`
(one row per job instance), `choices.tsv` (every open choice with its place in the paper).
