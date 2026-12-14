# FormulaRL Milestone 8 experiment report

The corrected 220 km/h clone is the milestone’s fastest learned policy with complete reserved-suite results. It completed six of six fallback reserved laps and both sections, with a 170.714694 s lap median and a 28.003862 s paired median gain over the matched Milestone 7 PPO reference. The development-selected 280 km/h clone and its racing PPO child each completed three of six laps and zero of two sections on the primary reserved suite. The manual 501,760-interaction PPO run from the 220 clone preserved development completion and slowed all ten paired laps.

## Simulator and diagnosis

All runs use the 6,948.564 m provisional Spa simulation, calibrated closed-aero dry vehicle, 50 ms control interval and 10 ms RK4 substeps. The earlier 200k model inherited the pace of its original expert. Its mean forward speed was 125.72 km/h, mean peak was 193.86 km/h, and it spent about 16.4 s above 180 km/h per lap. It used mean throttle and brake requests of 0.178 and 0.031, with no full-lap control interval recording tyre utilization at or above 0.90. Deterministic inference replayed 41,538 archived decisions within `5.37e-7`. No deterministic actions clipped and only six observation components clipped, all on the lateral-offset field. The model's action, dynamics and projection paths have no 180–195 km/h ceiling. [Matched trajectory diagnosis and force probes](milestone8_diagnostics.md)

The original expert capped target speed at 180 km/h, lateral acceleration at 8.5 m/s², and combined force demand at 60% of the modeled ellipse. The existing surface-aware planner used a roughly 2 m grid and periodic acceleration and braking passes. Raising only the ceiling from 180 to 250 km/h saved 2.24 s across six matched sections. Relaxing the longitudinal and lateral planner margins under the same model saved a further 19.22 s with that ceiling. The 280 km/h combined pace variant completed 10/10 development laps and 4/4 sections, and improved all ten pairs against the 200k reference by a median 44.946 s. Modelled grip, power, braking force, projection and geometry checks apply on all rollouts. [Candidate limits, section results, track anomalies and force use](milestone8_expert.md)

From 220 / 250 / 280 km/h to 60 km/h, constant 10 m/s² braking requires 173 / 227 / 289 m before margins. The 38-feature `spa-v1` observation samples curvature to 260 m and grade, normal curvature, bank and limits to 180 m. The expert also uses exact station and local surface kinematics plus its dense reference speed and derivative, which are absent from policy observations. This preview is sparse for some high-speed approaches. The targeted clone failures could be traced to steering oscillation and underrepresented slow starts, so the experiments retained `spa-v1`, the existing two-action interface and the `[64, 64]` actor. The results describe pace and reliability on a fixed provisional track. [Preview and reward analysis](milestone8_diagnostics.md)

## Expert data and imitation

The collector used the public Gymnasium `reset` and `step` methods and stored pre-action observations, bounded expert labels, executed actions, start conditions and terminal statuses. Profile-capped section resets use at most 90% of the planned centerline speed with randomized lateral and heading errors. Cap feasibility still depends on actual motion. Two aggressive perturbed expert starts spun through the supported body-forward speed floor despite carrying substantial total velocity. Both physics exits and every individual transition remain in the archive. Failed expert-only episodes were masked out of fitting.

| Collection | Complete laps / sections | Train / validation decisions | Observed spawn speed range |
| --- | ---: | ---: | ---: |
| 280 clean and perturbed starts | 8/8 / 34/36 | 24,422 / 9,303 | 43.95–239.68 km/h |
| 220 clean and perturbed starts | 8/8 / 36/36 | 28,822 / 11,082 | 46.16–152.36 km/h |
| 220 action-noise recovery, train-only | 4/4 / 22/22 | 21,777 / 0 | 44.51–114.13 km/h |

The 280 data contain 33,888 rows total, including the 163 excluded decisions. Training covers every one of 70 station bins, with 178–1,014 rows per bin. Braking comprises 28.9% of training labels, and 24.2% request absolute steering of at least 0.1. The pre-existing weighted loss emphasizes stronger braking and steering decisions. Dataset size was kept at eight qualifying lap starts and short targeted collections for each pace. Every supervised validation episode is disjoint from training. Corrective data preserve the original validation partition. The 220 recovery dataset perturbed execution by up to 0.014 normalized steering and 0.055 signed pedal for 5–12 decisions at a time, keeping exact expert labels separately. Each dataset manifest carries its archive SHA-256, configuration and source fingerprints, exact split and regeneration command. [280 manifest](../outputs/training/milestone8/demonstrations-pace-280/manifest.json) · [220 manifest](../outputs/training/milestone8/demonstrations-pace-220/manifest.json) · [220 recovery manifest](../outputs/training/milestone8/demonstrations-pace-220-noise/manifest.json)

| Imitation fit | Best epoch | Validation steering / pedal / brake-only pedal MAE | Validation weighted MSE | CPU fit, s |
| --- | ---: | ---: | ---: | ---: |
| 280 fresh, recovery normalization | 121 | 0.00312 / 0.04225 / 0.02921 | 0.06405 | 53.3 |
| 280 from 200k, parent normalization | 109 | 0.00336 / 0.04230 / 0.02869 | 0.06560 | 52.9 |
| 280 corrective round 1 | 81 | 0.00489 / 0.04082 / 0.02865 | 0.05552 | 52.4 |
| 280 corrective round 2 | 85 | 0.00469 / 0.04038 / 0.02810 | 0.05306 | 56.3 |
| 220 recovery | 136 | 0.00280 / 0.02815 / 0.01993 | 0.02890 | 71.4 |

The initial 280 clones completed zero of three screening laps and one or zero of four sections. Corrective round 1 collected 15,197 expert labels, including 13,301 on learner-executed decisions. It passed all four independent sections. All ten lap attempts went off track at 5,614.6–5,616.6 m after steering oscillations built up above 230 km/h on a gently curved approach. Both axles reached modeled saturation. Corrective round 2 collected 11,269 labels concentrated on that approach, retaining 10,362 learner-executed decisions. Its 9/10 completed development laps had median 154.331625 s and a 44.438 s paired median gain on the nine shared completions. It completed 3/4 sections. A randomized slow start in the quick 5,719–5,810 m region ended below the physics speed domain after excessive braking. A slow Eau Rouge reset went off-track near 968 m. Neither of the two failed attempts counts toward lap time. [Corrective round 1 collection](../outputs/training/milestone8/dagger-pace-280-round1/manifest.json) · [Round 1 evaluation](../outputs/training/milestone8/evaluation/bc-dagger-pace-280-round1-development/evaluation.json) · [Corrective round 2 collection](../outputs/training/milestone8/dagger-pace-280-round2/manifest.json) · [Round 2 evaluation](../outputs/training/milestone8/evaluation/bc-dagger-pace-280-round2-development/evaluation.json)

Round 3 collected 7,517 labels on slow randomized sections near the remaining failures. Best-validation epoch 58 fixed the 5,719 m reset, but completed only 1/10 development laps and 3/4 sections, with multiple new exits near 6,259 m. A screen of nine saved snapshots found that epoch 60 completed Eau Rouge and the 5,719 m traversal, then failed at the 752 m moving start. Round 4 returned to the more reliable round-2 actor and collected 7,710 labels near the two failure regions. The experimental supervised retention option kept that actor's clipped actions as targets on 50,888 earlier recorded states, while fitting actual expert labels on the new corrective states and reporting validation against the original expert. Independent evaluation took actions directly from each exported network. [Round 3 collection](../outputs/training/milestone8/dagger-pace-280-round3/manifest.json) · [Round 3 evaluation](../outputs/training/milestone8/evaluation/bc-dagger-pace-280-round3-development/evaluation.json) · [Snapshot screen](../outputs/training/milestone8/snapshot_screens.json) · [Round 4 collection](../outputs/training/milestone8/dagger-pace-280-round4/manifest.json)

Round-4 epoch 5 passed the first two failure screens and then went off track near 6,254 m. Epoch 10 passed all four screen starts and then all 10/10 development laps and 4/4 sections. It ran the default in 154.227093 s and the broad median in 154.607509 s, with 44.513 s paired median gain over 200k and a win in every pair. Its mean forward speed and mean per-lap peak were 161.819 and 281.600 km/h. The epoch-27 validation winner completed 0/10 laps despite 4/4 sections. The difference establishes the value of independent snapshot screening. [Retention screen](../outputs/training/milestone8/retention_snapshot_screens.json) · [Qualified development result](../outputs/training/milestone8/evaluation/round4-epoch010-development/evaluation.json) · [Epoch-27 evaluation](../outputs/training/milestone8/evaluation/bc-dagger-pace-280-round4-development/evaluation.json)

The 220 recovery clone completed 9/10 laps and 4/4 sections, with a 170.171056 s valid median and 28.972 s paired gain among nine completions. The only exit was at 774 m after sustained brake demand from a roughly 15 m/s moving start near 752 m. A targeted corrective collection retained 6,414 states from 25 perturbed starts near that region. [Recovery evaluation](../outputs/training/milestone8/evaluation/bc-pace-220-recovery-development/evaluation.json) · [220 corrective collection](../outputs/training/milestone8/dagger-pace-220/manifest.json)

The corrected 220 epoch-45 model passed all ten laps and four sections. It ran the default in 171.363383 s and the eight randomized-station traversals in median 171.026241 s. Its development median was 171.123924 s across the ten lap starts. Every paired lap improved over the 200k reference, with median gain 27.930895 s. Mean lap speed and mean per-lap peak speed increased to 146.540 and 221.399 km/h. The best development traversal was 169.506430 s from randomized seed 3101. [Qualified 220 clone development evaluation](../outputs/training/milestone8/evaluation/bc-dagger-pace-220-development/evaluation.json)

## Paired PPO optimization from the 200k actor

All three CPU runs used four workers, seed 1171, 32,768 new interactions, 32 PPO optimization epochs, learning rate `1e-5`, clip range 0.08, `progress-v1`, gamma 0.999 and frozen observation normalization. The 1,200/2,500 m comparison changed only section length. The third branch changed initial standard deviation to 0.025 on the 2,500 m configuration. Fresh optimizers started empty with actual learning rate `1e-5`. The two actual initial standard deviations were approximately 0.012, 0.012 and 0.025 as configured. Step-zero deterministic actions matched exactly across 32 public Gymnasium reset observations. The checkpoint audit separately verifies exact observation statistics at step zero and final.

| Branch | Active training, s | Internal final median, s | Development laps / sections | Development median, s | Paired median change vs 200k, s | Final KL / clip fraction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,200 m | 71.2 | 198.112202 | 10/10 / 4/4 | 199.351106 | +0.053889 | 0.00146 / 0.1003 |
| 2,500 m | 81.7 | 198.031430 | 10/10 / 4/4 | 199.449429 | +0.033595 | 0.00157 / 0.0872 |
| 2,500 m, std 0.025 | 55.6 | 198.489758 | 10/10 / 4/4 | 199.827874 | +0.477426 | 0.00060 / 0.0176 |

The internal step-zero median was 198.009714 s on the same three starts. With the longer horizon, six of ten laps improved over the 1,200 m branch by a paired median of 0.028 s. Raising initial exploration slowed all ten laps versus the matched 2,500 m branch by a paired median of 0.430 s. All final critics had slightly negative explained variance after the bounded updates, with final value losses of 47.07, 45.05 and 45.60. Mean per-lap maximum speeds increased slightly from the baseline but produced no paired median gain. The experiments use one training seed and provide engineering comparisons at this interaction budget. `progress-v1` retained the Milestone 7 scripted-outcome behavior. [1,200 m report](../outputs/training/milestone8/evaluation/ppo-1200-development/evaluation.json) · [2,500 m report](../outputs/training/milestone8/evaluation/ppo-2500-development/evaluation.json) · [Higher exploration report](../outputs/training/milestone8/evaluation/ppo-2500-std025-development/evaluation.json) · [Checkpoint audit](../outputs/training/milestone8/checkpoint_verification.json)

## PPO from faster actors

The first racing branch initialized from the 280 round-2 actor and reused the 2,500 m configuration. It finished all 32,768 interactions and 32 epochs in 52.6 s of active training. Final approximate KL was 0.00290, clip fraction 0.134, value loss 93.45 and explained variance −0.075. The final actor independently completed 9/10 laps and 3/4 sections at a 154.409920 s valid median. The paired median gain against the 200k reference was 44.364 s on nine completions. All nine laps were slower by a median 0.088 s relative to its exact cloned parent. Both branches failed the 5,719 m spawn and the Eau Rouge diagnostic reset. [Racing PPO run](../outputs/training/milestone8/ppo-pace-280/summary.json) · [Independent PPO evaluation](../outputs/training/milestone8/evaluation/ppo-pace-280-development/evaluation.json)

PPO from the qualified 220 clone used the same 2,500 m profile and completed 32,768 interactions in 40.0 s of active training. The internal three-start median changed from 170.186025 to 170.287759 s. Independent development finished 10/10 laps and 4/4 sections with a 171.236645 s median. Its final KL and clip fraction were 0.00176 and 0.1006. Both cloning and PPO produced a reliable approximately 171 s policy at this pace. [220 PPO run](../outputs/training/milestone8/ppo-pace-220/summary.json) · [220 PPO development evaluation](../outputs/training/milestone8/evaluation/ppo-pace-220-development/evaluation.json)

The final bounded racing PPO branch started from the qualified 280 epoch-10 clone, completed 32,768 interactions in 41.2 active seconds and passed 10/10 development laps and 4/4 sections. Approximate KL, clip fraction and explained variance were 0.00222, 0.137 and −0.075. The 154.598038 s development median and the 44.481539 s paired gain over 200k make this the selected racing PPO checkpoint. Against its exact clone parent, two of ten laps improved and the paired median change was +0.009739 s, so the clone leads the paired model selection. [Qualified 280 PPO run](../outputs/training/milestone8/ppo-pace-280-qualified/summary.json) · [Independent racing PPO development](../outputs/training/milestone8/evaluation/ppo-pace-280-qualified-development/evaluation.json)

### Manual 220 PPO at 500k

The user initialized a fresh PPO run from the corrected 220 epoch-45 actor with frozen observation normalization and the 2,500 m section profile. The 500,000 target produced 501,760 interactions, 490 PPO optimization epochs and 3,920 optimizer steps in 575.9 s of active training. Periodic evaluations were disabled. Periodic checkpoints were saved every 16,384 interactions. The two internal evaluation snapshots both finished 3/3 laps. The initial actor won the internal selection at 170.186025 s median, and the final checkpoint ran 170.593583 s. Intermediate saved checkpoints have no internal evaluation scores. Final approximate KL was 0.00151, clip fraction was 0.0901 and explained variance was 0.3281. [Run metadata](../outputs/training/milestone8/manual-ppo-pace-220-500k/metadata.json) · [Training summary](../outputs/training/milestone8/manual-ppo-pace-220-500k/summary.json) · [Evaluated snapshots](../outputs/training/milestone8/manual-ppo-pace-220-500k/evaluation.json) · [Selection record](../outputs/training/milestone8/manual-ppo-pace-220-500k/best_checkpoint.json) · [TensorBoard](../outputs/training/milestone8/manual-ppo-pace-220-500k/tensorboard/)

The separate final checkpoint evaluation completed 10/10 development laps and 4/4 diagnostic sections. Median lap time was 171.480212 s versus the parent’s 171.123924 s. All ten paired laps were slower by 0.290–0.408 s, with median loss 0.355644 s. This run showed no racing-performance gain at the tested settings. The parent’s fallback reserved result belongs to the clone, and the manual PPO child has development results only. [Manual final evaluation](../outputs/training/milestone8/evaluation/manual-pace-220-500k-final/evaluation.json) · [Parent development evaluation](../outputs/training/milestone8/evaluation/bc-dagger-pace-220-development/evaluation.json)

### Longer manual runs

Run these commands from the nested repository with the existing Windows venv. Each is a fresh initialized PPO experiment with its own destination. Use the same interaction budget and seed for horizon comparisons, then independently evaluate the final checkpoint and apply the completion gates before comparing lap times. With four 512-step workers, a 100,000 target rounds to 100,352 interactions. The short experiments used 400–623 active steps/s on this host. Independent rollout checks, export and process startup add measured wall time.

```powershell
$python = '.\.venv\Scripts\python.exe'
$old = 'outputs/training/milestone7/ppo-dagger-2-progress-200k/checkpoints/final-000000200704'
$clone = 'outputs/training/milestone8/bc-dagger-pace-220/checkpoints/bc-best-epoch-045'
$fastClone = 'outputs/training/milestone8/bc-dagger-pace-280-round4/checkpoints/bc-periodic-epoch-010'
& $python -m scripts.train_agent --config configs/training/spa_milestone8_ppo_1200.toml --initialize-actor $old --timesteps 100000 --output-dir outputs/training/milestone8/manual-ppo-1200-100k
& $python -m scripts.train_agent --config configs/training/spa_milestone8_ppo_2500.toml --initialize-actor $old --timesteps 100000 --output-dir outputs/training/milestone8/manual-ppo-2500-100k
& $python -m scripts.train_agent --config configs/training/spa_milestone8_ppo_2500.toml --initialize-actor $clone --timesteps 100000 --output-dir outputs/training/milestone8/manual-ppo-pace-220-100k
& $python -m scripts.train_agent --config configs/training/spa_milestone8_ppo_pace_280.toml --initialize-actor $fastClone --timesteps 100000 --output-dir outputs/training/milestone8/manual-ppo-pace-280-100k
& $python -m scripts.evaluate_agent --checkpoint outputs/training/milestone8/manual-ppo-pace-280-100k/checkpoints/final-000000100352 --scenarios configs/training/spa_milestone7_development.toml --output-dir outputs/training/milestone8/evaluation/manual-pace-280-100k-development
```

TensorBoard streams are in each run's `tensorboard/` directory. The checked-in configs and checkpoint manifests also capture the effective environment configuration, seed and optimizer settings. [PPO profiles](../configs/training/) · [All training runs](../outputs/training/milestone8/)

## Frozen selection and final evaluation

The fresh protocol fixes six lap starts and two sections, with two seam approaches and four randomized-station traversals. Both seeded moving sections exercise Kemmel and the chicane through the seam. The protocol SHA-256 `d3a44500b27af3453675ee20252f858c09d239bac82db745c50e73b39b81784c` was recorded before model selection. All fourteen Milestone 7 development scenarios were used for iterative decisions. The former Milestone 7 reserved suite was excluded from fresh testing. Candidates needed 10/10 valid development laps, 4/4 sections and valid physics and projection before ranking by median paired change against the 200k reference.

The selection record was frozen at 18:48:12 Budapest time on 13 December 2026, before any fresh reserved rollout. It preserves the model, normalization, manifest, scenario and development evaluation hashes. The selected model is epoch 10 from the 280 corrective retention fit. The selected racing PPO is the final 32,768-interaction checkpoint initialized from that epoch. Both are evaluated with deterministic predictions, frozen normalization and public environment transitions. [Reserved protocol](../configs/training/spa_milestone8_reserved.toml) · [Selection and hashes](../outputs/training/milestone8/selected_candidate.json)

| Policy | Development laps / sections | Default lap, s | Median of all ten, s | Mean max forward speed, km/h |
| --- | ---: | ---: | ---: | ---: |
| Original conventional controller | 10/10 / 4/4 | 200.601202 | 200.490481 | 180.01 |
| Original DAgger 2 | 10/10 / 4/4 | 200.487425 | 200.419738 | 193.42 |
| Original DAgger 2 + PPO 200k | 10/10 / 4/4 | 199.394672 | 199.330763 | 193.86 |
| 280 conventional expert | 10/10 / 4/4 | 153.813109 | 153.890427 | 280.00 |
| Selected 280 clone | 10/10 / 4/4 | 154.227093 | 154.607509 | 281.60 |
| Selected racing PPO | 10/10 / 4/4 | 154.235802 | 154.598038 | 281.60 |

A default lap starts at the simulator's provisional seam. A randomized-station traversal measures one full circuit beginning from its own moving start. The 280 clone's randomized-station median is 154.960769 s and the racing PPO's is 154.958320 s. In the baseline suite, the 200k actor is a separate child from the DAgger 2 actor that originally owned the old reserved result. [Conventional development](../outputs/training/milestone7/evaluation/controller-development/evaluation.json) · [DAgger 2 development](../outputs/training/milestone7/evaluation/dagger-2-best-development/evaluation.json) · [200k development](../outputs/training/milestone7/evaluation/dagger-ppo-200k-final/evaluation.json) · [280 expert development](../outputs/training/milestone8/experts/full/pace-280/evaluation.json) · [Qualified cloned actor](../outputs/training/milestone8/evaluation/round4-epoch010-development/evaluation.json) · [Qualified PPO actor](../outputs/training/milestone8/evaluation/ppo-pace-280-qualified-development/evaluation.json)

| Lap-averaged development metric | Original PPO 200k | 280 expert | Selected clone | Racing PPO |
| --- | ---: | ---: | ---: | ---: |
| Mean forward speed, km/h | 125.72 | 162.22 | 161.82 | 161.81 |
| Time above 180 km/h, s | 16.42 | 59.50 | 59.39 | 59.36 |
| Time above 200 km/h, s | 0.00 | 43.94 | 43.50 | 43.61 |
| Time above 220 km/h, s | 0.00 | 30.26 | 29.96 | 30.11 |
| Time above 250 km/h, s | 0.00 | 13.06 | 12.81 | 13.03 |
| Minimum CG clearance across laps, m | 1.833 | 1.858 | 1.866 | 1.864 |
| Mean peak combined rear tyre utilization | 0.740 | 0.998 | 1.000 | 1.000 |
| Mean rear intervals with a peak at or above 0.95, s | 0.000 | 0.135 | 1.030 | 0.855 |

The higher-speed policies both enter the modeled combined rear force limit. Their logged peak intervals bound exposure. Continuous substep duration at saturation is unavailable from the saved replays. All fourteen final development rollouts were physically and geometrically valid for both actors. The full comparison includes per-episode speed distributions, throttle and brake histograms, heading and lateral errors, grip, clearance, outcomes, and the station-wise accumulation of lap time. [Development comparison data](../outputs/training/milestone8/diagnostics/final-development/comparison.json) · [Speed, time, controls and tyres by station](../outputs/training/milestone8/diagnostics/final-development/driving_comparison.png) · [Paired lap-time plot](../outputs/training/milestone8/diagnostics/final-development/paired_lap_times.png) · [PPO training curves](../outputs/training/milestone8/diagnostics/final-development/training_curves.png) · [Imitation curves](../outputs/training/milestone8/diagnostics/final-development/imitation_curves.png)

### Primary reserved results

| Policy | Laps | Sections | Completed-lap median, s | Paired median gain over 200k, s |
| --- | ---: | ---: | ---: | ---: |
| Original conventional controller | 6/6 | 2/2 | 199.831754 | −1.198453 over 6 laps |
| Original DAgger 2 | 5/6 | 2/2 | 199.953366 | −0.908177 over 5 laps |
| Original DAgger 2 + PPO 200k | 6/6 | 2/2 | 199.020770 | Reference |
| 280 conventional expert | 6/6 | 2/2 | 153.964144 | 45.372369 over 6 laps |
| Frozen 280 clone | 3/6 | 0/2 | 154.131695 | 44.840956 over 3 laps |
| Frozen racing PPO | 3/6 | 0/2 | 154.154903 | 44.822285 over 3 laps |

Both 280 actors completed the two perturbed seam starts and the fourth randomized-station lap. Each of the other three randomized-start laps ended with `unsupported_low_speed`. Each actor recorded zero full-lap off-track or invalid-geometry failures. The rolling Kemmel **section** ended off track, and the rolling chicane **section** ended with `unsupported_low_speed`. Both reports recorded zero invalid projection steps. Replay traces show sustained braking with small heading errors on the 4,186 m and 258 m resets. The 5,130 m reset and rolling chicane lost body-forward speed during spins with no braking near the exit. These results establish a reserved-start reliability gap for both 280 actors. The primary selection was frozen before those starts were evaluated. [Original controller](../outputs/training/milestone8/experts/reserved/full/baseline/evaluation.json) · [DAgger 2](../outputs/training/milestone8/evaluation/reserved/dagger2/evaluation.json) · [200k PPO](../outputs/training/milestone8/evaluation/reserved/ppo200k/evaluation.json) · [280 expert](../outputs/training/milestone8/experts/reserved/full/pace-280/evaluation.json) · [280 clone](../outputs/training/milestone8/evaluation/reserved/clone/evaluation.json) · [Racing PPO](../outputs/training/milestone8/evaluation/reserved/racing-ppo/evaluation.json)

### Independent 220 fallback results

After the primary result, a separate fallback suite was defined with six new lap starts and two new moving sections. The corrected 220 epoch-45 clone was selected among the qualified 220 candidates using original development pairs. Its identity and the new protocol were frozen before the fallback rollouts. The fallback suite supplies separate evidence for the 220 policy on the same simulated circuit. [Fallback protocol](../configs/training/spa_milestone8_fallback_reserved.toml) · [Frozen fallback selection](../outputs/training/milestone8/fallback_selection.json)

| Policy | Laps | Sections | Completed-lap median, s |
| --- | ---: | ---: | ---: |
| Corrected 220 clone | 6/6 | 2/2 | 170.714694 |
| Milestone 7 PPO 200k | 6/6 | 2/2 | 199.066745 |

The 220 clone improved all six matched laps by 27.358–31.600 s, with a paired median gain of 28.003862 s. Both policies completed the suite with zero invalid projection steps or physics exits. These results cover the recorded starts on provisional Spa and establish the 220 clone as the reliability-backed learned checkpoint for this handover. [Fallback clone results](../outputs/training/milestone8/evaluation/fallback-reserved/clone220/evaluation.json) · [Matched PPO reference](../outputs/training/milestone8/evaluation/fallback-reserved/ppo200k/evaluation.json)

### Checkpoints and replays

- The reliability-backed learned checkpoint is [corrected 220 epoch 45](../outputs/training/milestone8/bc-dagger-pace-220/checkpoints/bc-best-epoch-045/). Its fastest development replay is [169.506430 s, seed 3101](../outputs/training/milestone8/evaluation/bc-dagger-pace-220-development/seed_3101.csv).
- The development-selected 280 bundle is [corrective round 4, epoch 10](../outputs/training/milestone8/bc-dagger-pace-280-round4/checkpoints/bc-periodic-epoch-010/). Its fastest replay is [153.819618 s, seed 3101](../outputs/training/milestone8/evaluation/round4-epoch010-development/seed_3101.csv). The [selected 280 racing PPO bundle](../outputs/training/milestone8/ppo-pace-280-qualified/checkpoints/final-000000032768/) also has the primary reserved reliability gap.
- The fastest completed neural-network replay overall is [153.787206 s, round-2 clone, seed 3101](../outputs/training/milestone8/evaluation/bc-dagger-pace-280-round2-development/seed_3101.csv). That actor completed 9/10 development laps and 3/4 sections. This replay measures a randomized-start traversal.
- The manual 500k run retains its [step-zero selected bundle](../outputs/training/milestone8/manual-ppo-pace-220-500k/checkpoints/periodic-000000000000/) and [final training bundle](../outputs/training/milestone8/manual-ppo-pace-220-500k/checkpoints/final-000000501760/).

## Protected artifacts and verification

The user manually verified all 128 tests, Ruff lint and formatting, `pip check` and Git whitespace checks. The final review independently rehashed the previous inventories and frozen selection records, loaded existing checkpoint bundles on CPU, and ran the existing Three.js parser and interpolation against 378 saved trajectories, including the reserved suites and manual 500k evaluation. The previous viewer TypeScript check and Vite production build passed, with Vite’s bundle-size warning. [Checkpoint verification](../outputs/training/milestone8/checkpoint_verification.json) · [Final integrity audit](../outputs/training/milestone8/final_handover_integrity.json) · [Replay compatibility](../outputs/training/milestone8/replay_verification.json)

- The Milestone 7 protected inventory matched 1,637/1,638 hashes. The changed path is the Milestone 8 planner source `formularl/spa_controller.py`. The original bytes match the archived hash at the starting Git revision. The additional Milestone 7 snapshot matched all 428 artifacts and reports. The provisional simulation inventory matched all 319 entries. The rehash covered the frozen reconstruction, calibration, simulator geometry, earlier training outputs and viewer assets.
- The older viewer-phase inventory matched 747/759 entries in the saved file. Its twelve differences are source and test files across revisions. The older calibration and environment inventories matched 56/58 and 850/852 respectively. Their two differing physics source files per inventory already had their current contents at the start of Milestone 8. The audit lists the exact paths, expected hashes and current hashes.
- All 57 recorded selection, protocol, evaluation and checkpoint fingerprints matched. The five independent source manifests verified all 28 files. The LiDAR archive and all 27 inventoried extracted members matched. The simulation `spa_v1.npz` and its saved reproduction both matched SHA-256 `10f78e990aa75228e463247f1d725f0ed3f9d4a8847b06a45c13a8fedd31ac16`. The calibrated vehicle profile matched `2a580f6f945172e5cf30ba0b9ce0321fbe24098acacb45ec51186c34ac9ec3ce`.
- The prior Milestone 7 checkpoints loaded on CPU. The bounded PPO bundles preserved their parent observation statistics. The manual run’s 32 checkpoint manifests, model ZIP contents and saved normalization statistics verified. The manual step-zero actor parameters exactly match the parent’s actor parameters, and all 32 bundles carry the parent’s frozen observation statistics. The saved manual final evaluation points to the verified final policy and normalizer. The manual run’s recorded launch source fingerprints match the current files.

## Storage audit and cleanup review

The saved read-only storage audit measured 7,655,351,231 logical bytes on 13 December 2026, including 3,941,453,913 bytes in the venv, 2,019,186,727 in the scientific cache and 1,554,051,561 in outputs at audit time. The saved dry run identified 26 protected candidate bundles totaling 389,272,532 bytes and zero files eligible for deletion. The 9,931,707-byte duplicate verification archive matched SHA-256 `3c0da0e26927122630dac7e2d97b1ad0fe4aba14def5d105734072b4533e292e`. Its manifest and report references protect the duplicate. The utility’s tests exercised plan staleness, active-run checks, Windows junction handling and whole-bundle application in temporary fixtures. [Storage audit](../outputs/training/milestone8/artifact-management/storage-audit-233c499abb73132a36a724cb8048dfa1db422e7854f994958c1deb592d49cd26.json) · [Saved zero-deletion plan](../outputs/training/milestone8/artifact-management/cleanup-plan-96e5bba0d2e42bae239e7d06a6f8a78cd85650bc663755b56295f4a996fddd6a.json)

The default command is a read-only dry run. The second command is the manual application command for the specific saved zero-deletion plan. Execute from the nested checkout.

```powershell
& .\.venv\Scripts\python.exe -m scripts.manage_artifacts
$planId = '96e5bba0d2e42bae239e7d06a6f8a78cd85650bc663755b56295f4a996fddd6a'
& .\.venv\Scripts\python.exe -m scripts.manage_artifacts --apply-plan "outputs/training/milestone8/artifact-management/cleanup-plan-$planId.json" --confirm $planId
```

## Logical commit groups

These four groups cover all 25 changed or new repository files. Bulk experiment outputs are Git-ignored.

| Group | Files |
| --- | --- |
| Parameterize and validate Spa expert pace | `formularl/spa_controller.py`, `formularl/training_eval.py`, `scripts/evaluate_spa_experts.py`, `tests/test_spa_track.py`, `configs/training/spa_milestone8_expert_220.json`, `configs/training/spa_milestone8_expert_280.json` |
| Collect corrective data and train racing policies | `formularl/imitation.py`, `formularl/training.py`, `scripts/generate_demonstrations.py`, `scripts/train_imitation.py`, `tests/test_training.py`, `configs/training/spa_milestone8_ppo_1200.toml`, `configs/training/spa_milestone8_ppo_2500.toml`, `configs/training/spa_milestone8_ppo_2500-std025.toml`, `configs/training/spa_milestone8_ppo_pace_280.toml` |
| Audit generated storage and confirm cleanup plans | `scripts/manage_artifacts.py`, `tests/test_manage_artifacts.py` |
| Record evaluation protocols, diagnostics and handover | `configs/training/spa_milestone8_reserved.toml`, `configs/training/spa_milestone8_fallback_reserved.toml`, `scripts/analyze_spa_racing.py`, `scripts/probe_spa_racing_limits.py`, `docs/milestone8_diagnostics.md`, `docs/milestone8_expert.md`, `docs/milestone8_progress.md`, `docs/milestone8_report.md` |

The completed handover and remaining reliability limitation are summarized in the progress checkpoint. [Progress checkpoint](milestone8_progress.md)
