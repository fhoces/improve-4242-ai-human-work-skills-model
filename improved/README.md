# Celis, Huang and Vishnoi (ICML 2025): the Figure 1 example, coded from the paper

The report is [../IMPROVEMENT-REPORT.md](../IMPROVEMENT-REPORT.md).

- `code/model.py`: the model of Section 2 (linear ability profiles, scaled uniform noise and two other noise forms, errors averaged up to the
  job, success when the job error is at most the threshold) and the band of Theorem 3.2.
- `code/run_all.py`: the Figure 1 example over 200 job instances, three variants named before the run, the summaries.
- `code/selftest.py`: seven tests of the model on a test instance of its own.
- `test/compare.py`: the comparison with the printed numbers (they live only here). `test/check_pipeline.py`: checks of the instance draws, the
  formula of the rise and the abilities at 0.2 and 0.8, recomputed by another method. `test/plant.py`, `test/plant_pipeline.py`: planted
  errors. `test/diagnostic_location.py`: the diagnostic after the miss.
- `inputs/settings.json`: the printed settings and our choices. `log/frozen.txt`: the dated note of choices written before any run.
