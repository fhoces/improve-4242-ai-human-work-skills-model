# Improvement report: the phase transition in job success, run from the model as printed

| | |
|---|---|
| Study | A Mathematical Framework for AI-Human Integration in Work |
| Authors | L. Elisa Celis, Lingxiao Huang and Nisheeth K. Vishnoi, 2025 |
| Version used | ICML 2025 (PMLR volume 267), checked against arXiv 2505.23432 version 2 (https://arxiv.org/abs/2505.23432v2) |
| Census score before | 2 of 6: method described; the model is stated in full with its proofs, the example behind the main theorem uses a random draw that is not printed; no code or data published |
| Census score after | 4 of 6: the model runs from the study's own printed assumptions and the main number misses; mark "our code, from the paper; seeds of ours for the unprinted draw" |
| Date | 29 December 2026 |
| Done by | Claude Opus 5.5 (build, and a second check by a new agent), under the census project's improvement protocol |
| Cost | 4.49 dollars at API list prices: 2.19 for the searches, the code and its checks and 2.30 for the second check and this repository |

## 1. Summary
The authors published no code for the example that illustrates their main theorem (Theorem 3.2, Figure 1). This repository codes the model from the paper and runs the Figure 1 example with the printed settings, on 200 random job instances of our own. The text says a 4.3 percent rise in decision-level ability lifts job success from 0.2 to 0.8; our median is 2.9 percent, a miss under the census rule, so the study moves from 2 to 4.

## 2. What the authors published
The paper (arXiv and ICML versions) and conference slides. No code, no simulated values. Searched on 29 December 2026: three GitHub repository searches (no result), DataCite (no package), the arXiv record (still version 2, no code link), Hugging Face papers (not listed), Papers with Code (service retired), the site of Lingxiao Huang (the paper, no code). The first look of 25 and 26 December found the same. The OpenReview page of the paper and the publications page of Nisheeth Vishnoi, opened in a browser at that time, gave no code or values.

## 3. What was improved
`code/model.py` codes the model of Section 2: linear ability profiles, uniform noise scaled to stay within 0 and 1, subskill errors averaged into the job error, success when the error is at most the threshold. It also codes Theorem 3.2: the critical ability where the expected error equals the threshold, and the transition width of the theorem.

`code/run_all.py` runs the Figure 1 example: 20 skills, threshold 0.25, action-level ability 0.4, noise 0.1, difficulties drawn uniformly. For each of 200 job instances (seeds 1 to 200) it draws 50,000 noise realizations, finds for each realization the smallest decision-level ability at which the job succeeds, and reads the abilities at success probabilities 0.2 and 0.8. It reports the relative rise between them, its median over instances, and its spread. It also runs three variants named before the run.

## 4. How it was checked
- The choices, the decisive number, the match rule, the seeds and the number of draws were written down and dated before any run.
- Seven tests (hand values, range of performance, mean and variance of the job error against their formulas, two ways of computing the success probability, monotonicity, the theorem's band). Six planted errors (a wrong sign in the profile, the ability scale reversed, unscaled and unclipped noise, the success test reversed, a maximum in place of the average, no noise at the action level) each make at least one test fail.
- Main result: relative rise of decision-level ability from P = 0.2 to P = 0.8, median over 200 instances 2.93 percent (5th to 95th percentile 2.02 to 4.69) against the printed 4.3. Miss: outside the 4 percent band and does not round to 4.3. The printed 4.3 lies inside our spread over draws of the difficulties, and two of the 200 instances pass on their own. The rule written before the run lets the median decide, because the paper does not print its draw; under that rule the level is a miss.
- Side numbers: ability at P = 0.2, median 0.592 against the printed 0.492; at P = 0.8, median 0.609 against 0.513. Both miss. These depend mostly on the unprinted draw.
- Theorem 3.2: its band held in all 200 instances.
- Variants (diagnostics): noise not scaled, clipped to 0 and 1: median 10.8 percent. Random tasks of 5 skills: 3.2 percent. Truncated normal noise: 18.9 percent. None matches.
- Diagnostic after the miss: in the 13 instances whose transition starts within 4 percent of the printed 0.492, the median rise is 3.6 percent (3.1 to 4.4). This is a diagnostic only. It does not find the draw behind the printed figure. The width of the transition (0.017 in the median instance) is shorter than the printed 0.021; 23 of 200 instances reach 0.0205.
- The self-tests use a test instance of their own (not one of the 200). Its transition, from 0.5405 to 0.5579 (3.2 percent), was seen before the main run. It changed no choice, and a dated line added below the note says so.
- A second check, by a new agent that had not built the code, first wrote its own simulation from the paper and the dated note, with a different method (a fine grid of ability and a direct count of successes, its own noise draws). Its median was 2.92 percent (5th to 95th percentile 2.00 to 4.72); the unscaled noise gave 10.7 percent. It then added four pipeline checks (one distinct draw per instance, the formula of the relative rise, the draw recomputed from its seed, and the abilities at 0.2 and 0.8 recomputed by direct count for three instances) and five planted errors. Two of these (the same difficulties for every seed, and the rise divided by the upper value) passed the seven self-tests and are caught by the new checks. No number changed.
- A run from a clean copy gave the same files.

## 5. What it does not do
It does not rebuild the draw of difficulties behind Figure 1, which is not printed; the printed numbers may come from one draw. It does not rebuild Figure 1(b) and 1(c), Theorem 3.3 or the occupational example of Figure 3. It does not test the theorem's proof; it checks the theorem's band on simulated instances.

## 6. Choices the paper does not state
The draw of difficulties (our seeds 1 to 200), the number of noise draws (50,000), the summary over instances (median), the size of tasks (the balanced form of the job error written in the example; random tasks of 5 skills as a variant), and the noise form (the scaled form defined in Section 2 and used in the worked example of Section 3.1; the example's text in Section 3.2 writes the noise without the scale, run as a variant). Before any run, a rough estimate made without code suggested that the scaled form gives a transition near the printed width and the unscaled one about three times wider. The dated note discloses this estimate; the choice rests on the model's definition. Both forms miss. Details in `out/choices.tsv`.

## 7. How to get the data
No data. The model runs from the settings printed in the paper, kept in `inputs/settings.json`.

## 8. How to run it
Python 3.11 with numpy 1.26 and scipy 1.13. From the folder `improved/`: `python3 code/run_all.py inputs` runs the tests, the main run and the variants (about 5 minutes on two cores) and writes `out/`. `python3 test/plant.py .` plants the six errors and checks that the tests catch each one. `python3 test/plant_pipeline.py .` plants five more on a short run and checks that the self-tests or the pipeline checks catch each one (about 30 seconds). `python3 test/diagnostic_location.py out` writes the diagnostic after the miss.

## 9. Files
`code/` the model, the run and the tests. `inputs/` the settings. `out/` results by instance, summaries, checks, choices. `test/` the comparison with the printed numbers, the pipeline checks, the planted errors and the diagnostic after the miss. `log/` the dated note of choices written before the run.

## Note of 29 December 2026: the 10 percent match rule

On 29 December 2026 the project lead changed the census project's match rule: a re-run number matches when it is within 10 percent of the printed number and in the same direction. The condition that it also round to the printed digits was dropped, and a printed bound is compared as the printed number. The rules for a match stated in this file are those in force when it was written (within 4 percent, and in some cases rounding to the printed digits). Under the new rule the level of this study, 4 of 6, does not change.
