# Milestone 7 progress checkpoint

## Baseline and experiment setup

- The nested checkout started with a clean `main` and passed all 116 baseline tests. Experiments use its existing Python virtual environment with SB3 2.9.2 and PyTorch 2.15.0+cu132.
- Original artifacts are covered by the pre-change inventory in `outputs/training/milestone7/protected_before.json`. New bulk outputs use `outputs/training/milestone7/`.
- The 2101–2103 and 3101–3105 starts are development evidence. The reserved scenario suite is recorded before policy selection and used once after selecting a candidate.

## Executed

- Expert acquisition finished with 56,243 decisions in 50 seconds. The collector retained 12 full laps, 24 recovery sections and two paired expert speed probes. The dataset has whole-episode splits and file fingerprints.
- The initial `[64, 64]` clone finished 140 epochs. The best-validation epoch had steering/pedal MAE 0.00210/0.02120, but only 1/4 development sections and 0/10 laps completed. Seven lap attempts ended below the physics speed domain and three went off track. The default failed after 237.4 m.
- Corrective round 1 produced 10,765 labels from learner-distribution driving. The best-validation corrective clone reached a median 84.4% on the four-scenario screen, with all four off-track exits at stations 6243–6245 m. The final supervised epoch performed worse in the same screen.
- A controlled 20-epoch supervised benchmark took 8.25 seconds on CPU and 10.08 seconds on CUDA. Subsequent cloning uses CPU.
- The recovery experiment produced two train-only collections with wider and milder additive perturbations to expert actions. A fresh clone used the wider collection with aggregate-data normalization and variance floors. The second DAgger collection targeted the 6243 m failure.
- The separately versioned `progress-v1` reward passed the paired scripted physical-outcome checks. The legacy terminal payment neutralized earlier progress in undiscounted return and heavily favored delaying failure after discounting.
- The recovery clone completed its first independent full Spa lap in 199.875902 s and finished 9/10 standard development laps and 4/4 sections. Both checkpoints from the second DAgger fit completed 4/4 screening laps. The legacy and revised-reward PPO branches reproduced the recovery actor's initial deterministic actions bit for bit.
- Initial full verification passed 122 tests, and all 1,638 protected artifact hashes matched.

## Selection and final evaluation

- The 1,200 m PPO branches both completed 51,200 interactions and the 300 m revised branch completed 16,384. Every internal snapshot completed 3/3 laps. The 1,200 m revised final improved the internal three-start median by 0.243 s, but completed 9/10 on the full development suite.
- The selected DAgger 2 epoch 4 checkpoint completed 10/10 development laps and 4/4 sections, and its identity was recorded before running the reserved scenarios. It completed all five fresh reserved laps, with median time 200.234989 s. No further model selection used reserved scenarios.
- The checkpoint audit verified exact initial actor equality on 1,024 CPU inference inputs and identical frozen observation statistics after PPO. The handover is in [the milestone report](milestone7_report.md).
- All 108 new replay CSVs passed the real Three.js replay parser. The final plots, evaluation reports, learning curves and test results are recorded in the handover. Tasks 17A–17H are complete.

## Final engineering handover

- The manually continued legacy pure PPO run finished at 3,002,368 cumulative steps and 3,665 PPO updates. The continuation added 1,998,848 steps, scored no laps and peaked at 54.94% median progress at step 1,146,880. Final median progress was 18.52%, with three low-speed exits. The run overlapped Milestone 7 edits and recorded a dirty checkout at launch. Use it as historical continuation evidence. [3M run summary](../outputs/training/ppo-spa-3m/summary.json)
- The user-run DAgger 2 + `progress-v1` PPO fit finished at 200,704 interactions and 196 PPO updates, with 42/42 internal laps across 14 evaluations. Its best and final checkpoint is `ppo-dagger-2-progress-200k/checkpoints/final-000000200704` under the milestone output directory. Both exports reproduce the same 10/10 development laps and 4/4 sections, with a 199.330763 s median. That is 1.089 s lower than the original DAgger 2 median and 1.160 s lower than the conventional controller median. All ten paired laps improved over the DAgger 2 parent. [200k run summary](../outputs/training/milestone7/ppo-dagger-2-progress-200k/summary.json) · [Final development evaluation](../outputs/training/milestone7/evaluation/dagger-ppo-200k-final/evaluation.json)
- The 200k checkpoint is the development reference for subsequent racing optimization. The original DAgger 2 checkpoint owns the five reserved results. No reserved scenarios were rerun in the handover.
- The handover confirmed CPU checkpoint compatibility, exact step-zero actor equality on 1,024 observations, frozen saved normalization, and identical best/final replay pairs. The pre-change inventory matched 1,638/1,638 hashes again. All 122 tests, Ruff lint and formatting, `pip check`, and Git whitespace checks passed. The full report records all changed files in commit order and the proposed controlled follow-up experiments. [Handover audit](../outputs/training/milestone7/handover_audit.json) · [Scientific report](milestone7_report.md)
