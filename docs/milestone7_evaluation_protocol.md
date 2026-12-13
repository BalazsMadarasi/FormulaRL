# Spa Milestone 7 evaluation protocol

The primary benchmark runs one continuous lap from each prescribed moving start
with a 300-second limit, using the calibrated vehicle on the existing provisional
Spa surface. The action interval, simulation validity checks and Gymnasium
terminations are unchanged. A lap counts only when the environment reports
`lap_complete`. Section finishes are scored separately. At a 6,948.564 m
horizontal station length, a completed 300-second lap requires a mean
station-progress speed of at least 83.38 km/h.

The evaluator uses deterministic policy predictions and the checkpoint's saved
observation transform. It records the action source, reset options, actual
initial conditions, outcomes and replay CSVs. The conventional controller may be
run against the same starts for comparison. Each learned-policy decision comes
from the policy observation and the frozen transform.

## Development

The development suite includes the deterministic default, all three original
development and all five former holdout seeds with the original PPO
random-station and perturbation settings, one explicit perturbed default
start and four diagnostic sections. Run subsets for initial screening and
compare full-lap and section denominators when reporting results. [Development scenarios](../configs/training/spa_milestone7_development.toml)

Select on full-lap completion rate, then no-task-failure rate, median lap progress
and median completed-lap time in that order. Compare candidates on the same
scenarios and time limit. A separately labeled 450-second competence benchmark
may help diagnose timeouts. Its horizon changes the policy's time-remaining
feature, so the resulting action sequence may also differ from the standard
benchmark.

## Reserved

The reserved suite fixes five new RNG seeds before training or selection.
Two cases perturb the seam start and three randomize the station and perturb
the initial driving state. All are full laps at the standard horizon. Keep
these seeds out of data collection, training and iterative evaluation. Once
selected on development, evaluate one final model on the complete reserved suite
and publish all five outcomes. If another model is selected after studying those
outcomes, reserve a new suite for its final evaluation. [Reserved scenarios](../configs/training/spa_milestone7_reserved.toml)

For a future multi-seed study, predeclare at least five independent training
seeds, identical demonstration and RL interaction budgets per comparison,
a shared development selection rule and a fresh reserved suite. Use the same
reserved starts for each frozen policy and conventional reference. Report
per-training-seed completion, time and failure outcomes, plus paired uncertainty
across training seeds. Keep the engineering run's reserved results separate
from the new study.

## Reproduce the development evaluation

Run from the nested checkout using the existing virtual environment.

```powershell
$python = ".\.venv\Scripts\python.exe"
$development = "configs/training/spa_milestone7_development.toml"
$checkpoint = "outputs/training/milestone7/bc-recovery/checkpoints/bc-best-epoch-135"
& $python -m scripts.evaluate_agent --checkpoint $checkpoint --scenarios $development --output-dir outputs/training/milestone7/evaluation/reproduction-recovery
& $python -m scripts.evaluate_agent --config configs/training/spa_initial.toml --baseline controller --scenarios $development --output-dir outputs/training/milestone7/evaluation/reproduction-controller
```

An evaluation directory contains `evaluation.json`, `track.csv` and one
`seed_*.csv` per scenario. The JSON maps names to seeds and records the model,
normalization and protocol SHA-256 fingerprints, the actual spawn and whether
the episode ran as a full lap or a bounded section. A selected subset keeps the
same scenario definitions. Use `--scenario default ppo-development-2101` for
a two-case reproducibility check. To investigate a timeout, run with
`--time-limit 450` and a separate output directory named for that horizon.

Launch the existing viewer with `scripts\launch_spa_viewer.cmd`. Choose
**Open replay CSV** and select a `seed_*.csv` from the evaluation directory.
The development evaluations use the default Spa road configuration. Use the
evaluation JSON for the interpolated finish time and the replay timeline for
recorded sample times. The geometry hash in the evaluation should agree with
the viewer export. [Viewer instructions](../viewer/README.md)

## Measured results

Every evaluation below used the 300-second horizon. No episode timed out, so an
extended-horizon run would address neither the observed low-speed failures nor
the off-track failures. The three original PPO development seeds are present in
every development screen. The default and exploratory subsets differ in size.

| Policy and scenarios | Valid laps | Valid sections | Median lap progress | Median valid lap |
| --- | ---: | ---: | ---: | ---: |
| Conventional controller, full development | 10/10 | 4/4 | 100% | 200.490 s |
| Pure PPO 606,208, original development | 0/3 | — | 26.8% | — |
| Pure PPO 1,003,520, original development | 0/3 | — | 21.2% | — |
| Pure PPO 3,002,368, original development | 0/3 | — | 18.5% | — |
| Plain BC best, full development | 0/10 | 1/4 | 5.2% | — |
| Plain BC final, four-case screen | 0/4 | — | 4.0% | — |
| DAgger 1 best, four-case screen | 0/4 | — | 84.4% | — |
| Recovery BC, full development | 9/10 | 4/4 | 100% | 199.157 s |
| DAgger 2 best, full development | 10/10 | 4/4 | 100% | 200.420 s |
| DAgger 2 + PPO 200k, full development | 10/10 | 4/4 | 100% | 199.331 s |
| Legacy PPO 1,200 m final, five-case screen | 4/5 | — | 100% | 198.356 s |
| Progress PPO 300 m final, four-case screen | 4/4 | — | 100% | 198.225 s |
| Progress PPO 1,200 m final, full development | 9/10 | 4/4 | 100% | 198.908 s |
| Selected DAgger 2 best, five reserved cases | 5/5 | — | 100% | 200.235 s |

Plain BC's default episode braked out of the model's speed domain at station
237.41 m. At station 221 m its heading error exceeded 13° in magnitude and both
tyres reached modeled utilization 1.0, while the conventional trace stayed
near the centerline and used light braking. DAgger 1's four exits clustered at
6,243.15–6,245.42 m. On the default run, the steering command RMS grew from
0.023 over 5,250–5,500 m to 0.132 over 6,000–6,200 m. It changed sign 22 times
over 5,750–6,200 m, compared with zero for the controller. Recovery BC and both
1,200 m PPO variants still braked below the supported speed domain on seed
3105, despite more than 5.8 m of boundary clearance. DAgger 2 finished that same
start in 201.616 s.

Recovery BC completed the default lap in 199.875902 s. The conventional
default was 200.601202 s with 124.82 km/h mean speed and 0.599/0.606 peak
front/rear utilization. The selected DAgger 2 default was 200.487425 s with
124.89 km/h mean speed, 193.54 km/h peak and 0.644/0.634 peak utilization.
DAgger 2 was faster on six of ten paired starts with a median change of
−0.095 s. The revised 1,200 m PPO final was faster than recovery BC on all
nine shared completions by 0.204–0.269 s (median 0.241 s) and reached
199.671807 s on the default start. Among the four shared screening completions,
the legacy PPO final and 300 m progress PPO final were slower than recovery BC
by median 0.157 s and 0.028 s respectively. These speed differences are from
one training seed on provisional geometry.

The 200k DAgger 2 PPO run's best and final evaluation directories contain
the same checkpoint and identical episode results. On the full development
suite, all ten laps were 0.760–1.093 s faster than the DAgger 2 parent, with a
0.934 s paired median gain. All four sections completed and all projections
were valid. The original DAgger 2 actor supplied the reserved-suite result. The 3M pure PPO
continuation was run during source development, so its legacy result carries
the provenance limitation described in the scientific report.
[200k development report](../outputs/training/milestone7/evaluation/dagger-ppo-200k-final/evaluation.json) · [Scientific report](milestone7_report.md)

The reserved selection record fixes `bc-dagger-2/checkpoints/bc-best-epoch-004`
before the reserved suite was opened. It led the learned candidates on the
full development lap completion rate. [Selection record](../outputs/training/milestone7/selected_checkpoint.json)

| Reserved seed | Actual start station (m) | Lap time (s) | Mean / peak km/h | Peak front / rear utilization |
| ---: | ---: | ---: | ---: | ---: |
| 728101 | 0.00 | 200.345977 | 124.98 / 193.53 | 0.635 / 0.636 |
| 728102 | 0.00 | 200.234989 | 125.05 / 193.54 | 0.645 / 0.634 |
| 728103 | 395.02 | 197.887711 | 126.53 / 193.53 | 0.640 / 0.633 |
| 728104 | 200.67 | 199.744829 | 125.36 / 193.54 | 0.667 / 1.000 |
| 728105 | 5,613.18 | 200.542750 | 124.86 / 193.55 | 0.632 / 0.634 |

All five reserved laps completed with valid projections. The closest recorded
CG boundary clearance was about 1.854 m. The final evaluation took 56.70 s
with a 679.6 MiB peak process working set on CPU. [Reserved evaluation report](../outputs/training/milestone7/evaluation/dagger-2-best-reserved/evaluation.json)

Replay examples include [the first completed default lap](../outputs/training/milestone7/evaluation/recovery-best-screen/seed_1171.csv),
[the selected policy's randomized reserved lap](../outputs/training/milestone7/evaluation/dagger-2-best-reserved/seed_728105.csv),
[the 1,200 m progress PPO default lap](../outputs/training/milestone7/evaluation/ppo-progress-1200m-final-development/seed_1171.csv)
and [the plain BC braking failure](../outputs/training/milestone7/evaluation/bc-best-development/seed_1171.csv).
The main plot bundle includes [completion and progress](../outputs/training/milestone7/plots/lap_progress.png),
[failure locations](../outputs/training/milestone7/plots/failure_locations.png),
[overlaid telemetry](../outputs/training/milestone7/plots/telemetry_07.png),
[supervised curves](../outputs/training/milestone7/plots/cloning_curves.png)
and [PPO development curves](../outputs/training/milestone7/plots/learning_curves.png).
