# Milestone 7 experiment report

FormulaRL recorded its first independent neural-network Spa lap in 199.875902 s with the recovery clone. DAgger 2 completed ten development laps, four sections and all five fresh reserved laps. Its user-run 200k PPO fine-tune is the fastest checkpoint verified on every development scenario, with 10/10 laps, 4/4 sections and a 199.330763 s median. The reserved result belongs to the original DAgger 2 actor.

| Task | Result |
| --- | --- |
| 17A | Diagnosed the pure PPO plateau from saved actions, trajectories, normalization, critic values and optimization scalars. |
| 17B | Generated and reproduced the 56,243-decision expert dataset with episode splits and coverage metadata. |
| 17C | Fit and exported standard PPO actors with supervised validation, early stopping and frozen normalization. |
| 17D | Ran independently controlled 300 s evaluations, full laps and targeted sections. |
| 17E | Ran two corrective rounds and the perturbed-expert comparison. Both corrective methods produced independent laps. |
| 17F | Reproduced the legacy reward, implemented and tested `progress-v1`, and compared reward modes and horizons. |
| 17G | Verified four clone-initialized PPO runs totaling 319,488 interactions, including the 200,704-interaction DAgger 2 fine-tune. |
| 17H | Exported evaluation reports, learning curves and viewer-compatible trajectories. |

## Baselines and method

The circuit remains the 6,948.564 m provisional Spa simulation with the calibrated dry vehicle profile and the existing 8 m/s lower limit of the bicycle model. Experiments retain the standard 50 ms control interval and 10 ms RK4 substeps. The controller completed all ten matched development laps and four sections. Its default lap was 200.601202 s at 124.8 km/h mean speed and 180.0 km/h maximum forward speed. Default peak front/rear tyre utilization was 0.599/0.606. Its minimum CG clearance was 1.869 m. The expert's speed ceiling is specific to its controller.

The pure-PPO pilot, 500k final, 606,208-step selected and 1,003,520-step final policies reached median full-lap progress of 2.9%, 16.1%, 26.8% and 21.2%, with no completed Spa laps. The 606k policy had sustained positive lateral offset on two runs that reached the same width transition at station 2,873 m. The near-6,700 m failures occur around a strong curvature reversal with limited braking margin. The diagnostics give the saved per-start traces, action saturation, normalization clipping, critic fit, entropy and reward computations. [Plateau diagnostics](milestone7_diagnostics.md)

The manually continued pure PPO run resumed from 1,003,520 steps and added 1,998,848 interactions and 2,440 PPO updates. The final bundle has 3,002,368 cumulative steps and 3,665 updates. Its 123 new three-start evaluations had zero completed laps. Best median progress was 54.94% at 1,146,880 steps. Final median progress fell to 18.52%, with all three attempts ending below the supported speed domain. The continuation took 3,105.6 s including evaluation and checkpointing, with 2,420.0 s of active training. [3M run history](../outputs/training/ppo-spa-3m/evaluation.json) · [Selected 3M continuation snapshot](../outputs/training/ppo-spa-3m/checkpoints/periodic-000001146880/manifest.json) · [3M final manifest](../outputs/training/ppo-spa-3m/checkpoints/final-000003002368/manifest.json)

The 3M continuation overlapped Milestone 7 source development. Its launch manifest records a dirty checkout at `8e19edd9`, while its 1M parent records a clean checkout at `abb3ed7a`. The launch snapshots agree on the training, evaluation, physics and legacy reward source hashes, the vehicle profile and geometry. The differences recorded at launch are the new demonstration module, new scenery exporter and revised viewer exporter. Startup fingerprints leave edits during the run unobserved, so the 3M trajectory is historical continuation evidence with imperfect provenance. [3M launch metadata](../outputs/training/ppo-spa-3m/metadata.json) · [Source fingerprint comparison](../outputs/training/milestone7/handover_audit.json)

The expert uses the exact station and local surface kinematics, a velocity-dependent near steering preview and a speed profile generated on a dense circuit grid. `spa-v1` includes body motion, normalized lateral and heading state, curvature samples to 260 m and road samples to 180 m. Geometry and current state capture part of the controller's inputs. Exact profile lookup, its derivative and dense preview are absent. All experiments use `spa-v1` with two normalized actions. The learned policy sees neither an expert speed command nor an expert action during independent driving.

## Expert data and supervised training

The collector used the public Gymnasium `reset` and `step` methods and captured the raw observation before each action, the expert label, executed action, seed, episode and state metadata. The 56,243-decision expert collection took 50.0 s and comprised 12 full laps, 24 recovery sections and two paired expert speed probes. The split assigned entire episodes to 40,574 training and 14,259 validation decisions. The 1,410 speed-probe rows were retained separately. The moderate perturbations included lateral offset, heading, spawn station and moving speed. An independent regeneration matched the archive fingerprint. [Collection design, coverage and manifests](milestone7_demonstrations.md)

The `[64, 64]` actor uses SB3's standard Tanh MLP and unsquashed diagonal Gaussian. Behavioral cloning fits the means with weighted MSE. The steering and signed pedal errors are scaled by 0.08 and 0.45 respectively. Higher steering magnitudes receive up to triple weight, and expert brake commands of at least 0.20 receive triple pedal weight. This gives corrective and braking labels more influence. The model's deterministic action uses SB3's normal clipping. PPO's log standard deviation and value network receive no supervised updates. Episode progress and time remaining were masked in supervised training, since their episode-relative values carry no information needed by the expert. The other 36 recorded fields retain their standard meanings and interface.

The initial CUDA training ran 140 epochs and 11,200 optimizer steps in 93.7 s including setup and export. Best validation was epoch 133 with weighted MSE 0.01933 and steering/pedal MAE 0.00210/0.02120. Training errors at that epoch were 0.00146/0.01667. On equivalent 20-epoch benchmarks CPU fit took 8.25 s and CUDA took 10.08 s. The full CUDA run allocated 41.6 MiB peak in PyTorch's GPU allocator. Later supervised runs used a single Torch CPU thread.

Low error on expert states failed to transfer to the learner's state distribution. The initial best clone completed one of four sections and zero of ten full laps. The longest reached 870.8 m. Its default lap developed large steering oscillations before the policy applied excessive braking at large heading and lateral-speed errors, ending at station 237.4 m. The near-centre demonstrations yielded small normalization variances on motion and attitude fields. The recovery experiment fits its statistics on aggregate training observations with recorded variance floors for lateral motion, steering and heading. Those transforms remain frozen for rollout and evaluation.

Corrective collection retained valid pre-action expert labels from learner states. Round 1 collected 10,765 decisions, with 6,924 learner actions and 3,841 expert actions. The best-validation corrective clone at epoch 88 ran 75.3–94.9% of a lap on four independent starts, then went off track at station 6,243–6,245 m on each. Its final epoch only managed 40.4% median progress. Round 2 targeted that approach and collected 14,433 decisions with two-second expert recovery blocks. Eleven of 15 collection sections completed without intervention. Three full laps failed despite late clearance-triggered expert intervention, identifying the usefulness of early corrective labels and the limited utility of querying the expert after the car has already departed from its normal operating regime. [Corrective rollout data](milestone7_demonstrations.md)

The recovery clone used the clean training episodes, first-round DAgger samples and 22,261 labels from successful rollouts in the stronger perturbed-expert collection. It was fitted from scratch on 73,600 decisions with the same 14,259 validation decisions. The fit ran 140 epochs and 20,160 updates in 76.5 s including setup and export. Epoch 135 completed the four-screen set without expert assistance. Its first default-start lap was 199.875902 s. The three randomized starts took 199.176572, 197.136405 and 197.221276 s. The clone's default average and maximum forward speeds were 125.27 and 181.35 km/h, with 0.616/0.636 peak front/rear tyre utilization. This result came from imitation and corrective demonstrations. The 300 s standard suite produced 9/10 laps with a median of 199.156820 s and 4/4 sections. The single low-speed exit started around station 3,551 m and advanced just 15.33 m, with 5.84 m clearance remaining. The source and final epoch are preserved independently. [Full standard evaluation](../outputs/training/milestone7/evaluation/recovery-best-development/evaluation.json) · [Cloning curves](../outputs/training/milestone7/bc-recovery/learning_curves.json)

With both corrective datasets, the targeted DAgger clone stopped at epoch 32 after validation loss failed to beat epoch 4 for 28 epochs. Epoch 4 and epoch 32 each completed 4/4 screening laps with medians of 199.709 s and 200.118 s respectively. Epoch 4 completed 10/10 development laps and 4/4 sections, including the 3,551 m start at which the recovery clone failed. Its default lap was 200.487425 s at 124.89 km/h average and 193.54 km/h peak, with 0.644/0.633 peak front/rear tyre utilization and 1.854 m minimum CG clearance. The matched median was 200.419738 s versus the controller's 200.490481 s, and six of ten laps were faster. The two corrective rounds supplied 25,198 learner-distribution labels alongside the original demonstrations. [Full standard evaluation](../outputs/training/milestone7/evaluation/dagger-2-best-development/evaluation.json) · [Epoch 4 screen](../outputs/training/milestone7/evaluation/dagger-2-best-screen/evaluation.json) · [Epoch 32 screen](../outputs/training/milestone7/evaluation/dagger-2-final-screen/evaluation.json)

| Best supervised checkpoint | Train steering / pedal MAE | Validation steering / pedal MAE | Validation weighted MSE | Full fit wall time |
| --- | ---: | ---: | ---: | ---: |
| Initial, epoch 133 | 0.00146 / 0.01667 | 0.00210 / 0.02120 | 0.01933 | 93.7 s |
| DAgger 1, epoch 88 | 0.00319 / 0.02271 | 0.00378 / 0.02460 | 0.02543 | 51.3 s |
| DAgger 2, epoch 4 | 0.00598 / 0.03629 | 0.00522 / 0.03102 | 0.03037 | 27.3 s |
| Recovery, epoch 135 | 0.00287 / 0.02613 | 0.00273 / 0.02564 | 0.01749 | 76.5 s |

## Reward and training horizon

The legacy environment charges a terminal amount that makes the undiscounted return of full-lap failures essentially constant at −7,273.564. Discounting at 0.999 then makes a zero-progress stationary failure at 250 seconds much more valuable than the same immediate failure (−96.87 vs −7,273.56). `progress-v1` uses 0.1 per signed metre of net progress, −0.5 per elapsed second, −5 on task failure and +5 for valid section or lap completion. It applies the same physics validation and termination. Both return definitions were measured on scripted 300, 600, 1,200 and 2,500 m sections and full-lap, late failure, no-movement, seam and time-limit examples. For physically valid movement in the supported speed domain, progress generally exceeds the time cost. The bounded failure term still permits a long, fast failed attempt to outscore a slow one, so policy selection prioritizes completions.

PPO uses 1,200 m randomized sections in the milestone profiles to expose sequences of corners. The matched reward comparison holds the optimizer and section length constant. The original 300 m section PPO configurations and results are kept as historical controls. Gamma remains 0.999, about a 50 s effective timescale at 20 controls per second. Fixed gamma isolates the reward comparison. Its full-lap implications and the critic scale under legacy reward are documented separately. [Reward and horizon probes](milestone7_diagnostics.md)

## Fine-tuning protocol

Each new PPO branch loads the deterministic actor and compatible actor feature extractor, keeps the exact frozen observation transform, initializes a fresh value network and starts with an empty PPO optimizer. Initialization measures policy agreement on 32 public Gym spawn observations at absolute tolerance `1e-6` and evaluates the initial policy before any updates. The parent actor remains available as a separate checkpoint. The initial learning rate is `1e-5`, exploration standard deviation `0.012`, clip range `0.08`, and each four-worker 2,048-transition rollout is optimized for two epochs. No expert supplies actions during PPO training or evaluation. [Fine-tuning profiles](../configs/training/spa_milestone7_ppo_legacy.toml)

| PPO reward and randomized section | Interactions | Optimizer steps | Active training | Train and evaluation | Median lap on 2101–2103 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Initial recovery clone | 0 | 0 | — | — | 197.221 s |
| Legacy, 1,200 m | 51,200 | 400 | 93.9 s | 339.1 s | 197.379 s |
| `progress-v1`, 1,200 m | 51,200 | 400 | 93.7 s | 340.0 s | 196.978 s |
| `progress-v1`, 300 m | 16,384 | 128 | 28.6 s | 135.9 s | 197.237 s |

All three branches completed 3/3 laps at each internal evaluation. The 1,200 m revised branch's best checkpoint was its final checkpoint, 0.243 s faster than the clone on the three-start median. The legacy and short-section branches selected the initialization at step zero. At the matched 16,384-step checkpoint, the 1,200 m revised branch took 197.326 s versus 197.237 s at 300 m. This checkpoint does not establish a longer-section performance advantage. The two 1,200 m branches finished at similar approximate KL (0.00178 and 0.00175 for legacy and revised), with value loss 6,101 and 50.4 in their own reward units. Final explained variance was 0.009 and 0.070. No preliminary critic fitting was used. [Legacy history](../outputs/training/milestone7/ppo-legacy/evaluation.json) · [Revised history](../outputs/training/milestone7/ppo-progress/evaluation.json) · [300 m history](../outputs/training/milestone7/ppo-progress-300m/evaluation.json)

The paired 1,200 m CPU runs used four workers per branch. Active throughput was approximately 545–547 interactions/s while other experiments also ran. The working-set snapshot was about 2,006 MiB legacy and 2,000 MiB revised per run, including workers. Sums of individual process peaks were approximately 3,089 MiB per run. Evaluation dominated both wall times, taking about 245–246 s per branch. [Process memory snapshot](../outputs/training/milestone7/ppo_resource_snapshot.json)

### DAgger 2 plus PPO at 200k

The user ran the same 1,200 m `progress-v1` profile with the original DAgger 2 epoch 4 actor. The 200,000 target rounded to 200,704 interactions across 98 rollouts, 196 PPO optimization epochs and 1,568 minibatch optimizer steps. Every internal snapshot passed the same three starts (42/42 attempts over 14 snapshots). Their median fell from 198.931 s at initialization to 198.010 s at the final checkpoint, which also won the internal selection. Training and evaluation took 641.5 s, including 220.0 s active training and 421.3 s of evaluation. Final approximate KL was 0.00139 and critic explained variance was 0.170. [Run summary](../outputs/training/milestone7/ppo-dagger-2-progress-200k/summary.json) · [Evaluation history](../outputs/training/milestone7/ppo-dagger-2-progress-200k/evaluation.json)

The best and final broader evaluations identify the same checkpoint and reproduce identical episode metrics and all 14 replay CSVs byte for byte. They represent one 14-scenario development result. All ten laps and four sections completed with zero off-track, low-speed, invalid-geometry or invalid-projection events. The lap median improved by 1.089 s from DAgger 2 and by 1.160 s from the controller. On paired starts, all ten laps were 0.760–1.093 s faster than DAgger 2, with a paired median gain of 0.934 s. The policy beat the controller on nine of ten starts and lost 0.305 s on seed 3105. All four sections improved over DAgger 2 by 0.044–0.309 s. [Best evaluation](../outputs/training/milestone7/evaluation/dagger-ppo-200k-best/evaluation.json) · [Final evaluation and replays](../outputs/training/milestone7/evaluation/dagger-ppo-200k-final)

| Full-development lap metric | Conventional controller | DAgger 2 | DAgger 2 + PPO 200k |
| --- | ---: | ---: | ---: |
| Median time, s | 200.490481 | 200.419738 | 199.330763 |
| Mean lap-average speed, m/s | 34.7742 | 34.7588 | 34.9217 |
| Mean lap-maximum speed, m/s | 50.0015 | 53.7264 | 53.8487 |
| Mean lap RMS lateral error, m | 0.05708 | 0.06981 | 0.07700 |
| Mean lap-peak front / rear tyre utilization | 0.599 / 0.607 | 0.635 / 0.666 | 0.776 / 0.740 |

The fastest 200k development lap was 197.285551 s, and the default lap was 199.394672 s. Minimum lap clearance across the suite was 1.833 m. Rear utilization reached 1.0 in diagnostic section 5173. The checkpoint has development evidence from one training seed. The five reserved laps remain evidence for the original DAgger 2 actor alone.

### Experience accounting

| Source | Acquired | Use |
| --- | ---: | --- |
| Clean expert collection | 56,243 decisions | 40,574 train, 14,259 validation, 1,410 speed probe |
| Strong and mild perturbed expert collection | 36,475 and 47,318 decisions | 22,261 successful rows from the stronger setting used by the recovery clone |
| DAgger rounds 1 and 2 | 10,765 and 14,433 interactions | Pre-action expert labels with the executed policy and episode outcomes recorded |
| Main supervised fits | 52,924 optimizer steps | Initial, DAgger 1, DAgger 2 and recovery runs |
| Device comparison | 3,200 supervised optimizer steps | Two 20-epoch fits on the same initial training split |
| Fine-tuning | 319,488 environment interactions | 51,200 legacy, 51,200 revised, 16,384 revised at 300 m, 200,704 from DAgger 2 |

Verification reruns, scripted probes and independent evaluations are outside those learning budgets. Expert decisions, supervised minibatches and PPO environment interactions represent different quantities.

## Evaluation protocol

The benchmark uses a 300-second limit and requires one complete net lap independently from the spawn point. Success requires at least 83.38 km/h average station progress. The original development and former holdout starts are development evidence. The new reserved suite was recorded separately before model selection. Lap and bounded section completions use their own denominators. Evaluation uses the standard horizon because the examined clone failures were physical exits and the competent clones already finished inside 300 s. The evaluator exposes an explicit horizon override for future timeout-driven investigations. [Evaluation protocol](milestone7_evaluation_protocol.md)

| Policy and independent benchmark | Laps | Sections | Median time | Report and replay CSVs |
| --- | ---: | ---: | ---: | --- |
| Conventional controller, full development | 10/10 | 4/4 | 200.490 s | [Controller](../outputs/training/milestone7/evaluation/controller-development) |
| Pure PPO 606k, original 2101–2103 | 0/3 | — | — | [Original evaluation](../outputs/training/evaluation/spa-1m-best) |
| Pure PPO 3M final, internal 2101–2103 | 0/3 | — | — | [Continuation history](../outputs/training/ppo-spa-3m/evaluation.json) |
| Initial clone, full development | 0/10 | 1/4 | — | [Initial clone](../outputs/training/milestone7/evaluation/bc-best-development) |
| DAgger 1, four-start screen | 0/4 | — | — | [DAgger 1](../outputs/training/milestone7/evaluation/dagger-1-best-screen) |
| DAgger 2, full development | 10/10 | 4/4 | 200.420 s | [DAgger 2](../outputs/training/milestone7/evaluation/dagger-2-best-development) |
| DAgger 2 + PPO 200k, full development | 10/10 | 4/4 | 199.331 s | [DAgger 2 + PPO 200k](../outputs/training/milestone7/evaluation/dagger-ppo-200k-final) |
| Recovery clone, full development | 9/10 | 4/4 | 199.157 s | [Recovery clone](../outputs/training/milestone7/evaluation/recovery-best-development) |
| PPO legacy final, five-start screen | 4/5 | — | 198.356 s | [Legacy](../outputs/training/milestone7/evaluation/ppo-legacy-final-screen) |
| PPO revised 1,200 m final, full development | 9/10 | 4/4 | 198.908 s | [Revised 1,200 m](../outputs/training/milestone7/evaluation/ppo-progress-1200m-final-development) |
| PPO revised 300 m final, four-start screen | 4/4 | — | 198.225 s | [Revised 300 m](../outputs/training/milestone7/evaluation/ppo-progress-300m-final-screen) |

The DAgger 2 epoch 4 checkpoint won on completion count before reserved evaluation. For the nine shared successful development laps, the first revised 1,200 m PPO branch ran 0.204–0.269 s faster per lap than its recovery-clone source, with a paired median gain of 0.241 s. Its default lap took 199.672 s versus 199.876 s for the clone and 200.601 s for the controller. Seed 3105 fell below the speed floor with both 51,200-interaction branches and the recovery clone. The DAgger 2 PPO branch completed seed 3105 in 200.856 s. Timing medians from different suites have different denominators. The original selection records each full development report fingerprint and the reserved bundle fingerprint. [Frozen selection](../outputs/training/milestone7/selected_checkpoint.json)

### Reserved evaluation

The selected checkpoint completed all five fresh reserved scenarios at the standard 300 s horizon in one independent run. The checkpoint fingerprint matched the frozen selection. Evaluation took 56.7 s of wall time. The median valid lap was **200.234989 s**, ranging from 197.887711 to 200.542750 s. The initial collection and final reserved result were about 22 minutes apart, including overlapped jobs and implementation between experiments.

| Seed | Lap time | Mean speed | Peak speed | Peak front / rear utilization | Minimum clearance |
| --- | ---: | ---: | ---: | ---: | ---: |
| 728101 | 200.345977 s | 124.98 km/h | 193.53 km/h | 0.635 / 0.636 | 1.854 m |
| 728102 | 200.234989 s | 125.05 km/h | 193.54 km/h | 0.645 / 0.634 | 1.855 m |
| 728103 | 197.887711 s | 126.53 km/h | 193.53 km/h | 0.640 / 0.633 | 1.855 m |
| 728104 | 199.744829 s | 125.36 km/h | 193.54 km/h | 0.667 / 1.000 | 1.854 m |
| 728105 | 200.542750 s | 124.86 km/h | 193.55 km/h | 0.632 / 0.634 | 1.854 m |

The reserved trajectories record the two perturbed seam starts and three randomized stations. The selected model supplied every action with frozen observation statistics. [Reserved report](../outputs/training/milestone7/evaluation/dagger-2-best-reserved/evaluation.json) · [Fastest reserved replay](../outputs/training/milestone7/evaluation/dagger-2-best-reserved/seed_728103.csv) · [Low-speed failure replay](../outputs/training/milestone7/evaluation/ppo-progress-1200m-final-development/seed_3105.csv)

## Verification

- The handover rehashed all 1,638 files in the original protected inventory with zero mismatches. Coverage includes the original pure PPO checkpoints, evaluation exports and logs, scientific reconstruction, provisional Spa geometry, calibrated vehicle profiles and viewer assets. [Handover audit](../outputs/training/milestone7/handover_audit.json)
- Legacy reward remains the configuration default. The handover's analytical probe output matched the original JSON byte for byte. Reward regression tests compare state and termination for both modes at completion, low-speed failure and timeout, and the original paired Spa probes covered identical transitions and outcomes across the wider scenarios. [Handover legacy probe](../outputs/training/milestone7/handover_legacy_reward_probe.json) · [Spa reward probes](../outputs/training/milestone7/diagnostics/reward_probes.json)
- The handover loaded the DAgger 2 source, PPO step zero, 200k final, 1M parent and both 3M continuation bundles on CPU. The 200k step-zero actions exactly matched the source on 1,024 saved observations. The final actions differed and the optimizer contained trained state. The serialized source, step-zero and final DAgger-derived normalizers all have identical means, variances, clipping, epsilon and count (`40574.0001`). Observation normalization is frozen and reward normalization is disabled. Pickle SHA-256 values differ by bundle, and each evaluation fingerprint matches its actual checkpoint files. Pure PPO's saved training statistics continue to advance and the loader freezes them for inference. [Handover audit](../outputs/training/milestone7/handover_audit.json) · [Earlier checkpoint audit](../outputs/training/milestone7/checkpoint_audit.json)
- The existing Three.js parser accepted all 108 original Milestone 7 replay CSVs. The handover checked the 14 new best/final replay pairs for identical bytes, episode length, terminal outcome and valid projections. The plots linked here cover the original Milestone 7 runs. [Replay audit](../outputs/training/milestone7/replay_verification.json) · [200k replay hashes](../outputs/training/milestone7/handover_audit.json) · [Lap progress](../outputs/training/milestone7/plots/lap_progress.png) · [Failure map](../outputs/training/milestone7/plots/failure_locations.png) · [Cloning curves](../outputs/training/milestone7/plots/cloning_curves.png) · [Initial PPO curves](../outputs/training/milestone7/plots/learning_curves.png)
- All 122 tests passed. Ruff lint and formatting, `pip check`, and Git whitespace checks passed. The repository ignores bulk demonstration archives, replay output, event logs and model bundles.
- Source review covered the reward and termination changes, checkpoint schema and resume compatibility, actor transfer, demonstrations, observation normalization, named evaluation protocols, diagnostics, exports and focused tests. The handover changed documentation only.

## Checkpoints and logs

Paths below are relative to `outputs/training/milestone7/`. Each run directory includes its metadata and TensorBoard event files. The supervised runs also include `learning_curves.json` and the PPO runs include `evaluation.json` and `summary.json`.

| Run | Best checkpoint | Final checkpoint |
| --- | --- | --- |
| Initial clone | `bc/checkpoints/bc-best-epoch-133` | `bc/checkpoints/bc-final-epoch-140` |
| DAgger 1 | `bc-dagger-1/checkpoints/bc-best-epoch-088` | `bc-dagger-1/checkpoints/bc-final-epoch-100` |
| DAgger 2, reserved-tested source | `bc-dagger-2/checkpoints/bc-best-epoch-004` | `bc-dagger-2/checkpoints/bc-final-epoch-032` |
| Recovery clone, PPO source | `bc-recovery/checkpoints/bc-best-epoch-135` | `bc-recovery/checkpoints/bc-final-epoch-140` |
| PPO legacy | `ppo-legacy/checkpoints/periodic-000000000000` | `ppo-legacy/checkpoints/final-000000051200` |
| PPO progress | `ppo-progress/checkpoints/final-000000051200` | `ppo-progress/checkpoints/final-000000051200` |
| PPO progress 300 m | `ppo-progress-300m/checkpoints/periodic-000000000000` | `ppo-progress-300m/checkpoints/final-000000016384` |
| DAgger 2 + PPO 200k, development reference | `ppo-dagger-2-progress-200k/checkpoints/final-000000200704` | `ppo-dagger-2-progress-200k/checkpoints/final-000000200704` |

## Changed files and commit grouping

1. Reward and plateau diagnostics. `formularl/driving_env.py`, `formularl/training_config.py`, `scripts/probe_training_reward.py`, `scripts/probe_spa_milestone7_reward.py`, `scripts/analyze_spa_ppo_plateau.py`, `tests/test_driving_env.py`, `docs/milestone7_diagnostics.md`.
2. PPO transfer and controlled profiles. `formularl/training.py`, `scripts/train_agent.py`, `tests/test_training.py`, `configs/training/spa_milestone7_ppo_legacy.toml`, `configs/training/spa_milestone7_ppo_progress.toml`, `configs/training/spa_milestone7_ppo_progress_300m.toml`.
3. Expert collection and imitation. `formularl/demonstrations.py`, `formularl/imitation.py`, `scripts/generate_demonstrations.py`, `scripts/train_imitation.py`, `tests/test_demonstrations.py`, `docs/milestone7_demonstrations.md`.
4. Evaluation, plots and handover. `formularl/training_eval.py`, `scripts/evaluate_agent.py`, `scripts/plot_spa_learning.py`, `tests/test_training_eval.py`, `configs/training/spa_milestone7_development.toml`, `configs/training/spa_milestone7_reserved.toml`, `docs/milestone7_evaluation_protocol.md`, `docs/milestone7_progress.md`, `docs/milestone7_report.md`.

## Reproducibility and next experiment

Run the commands from the nested checkout using the existing `.venv`. New artifacts live under `outputs/training/milestone7/`. Load any run's `seed_*.csv` using **Open replay CSV** in the existing Three.js viewer after `./scripts/launch_spa_viewer.cmd`. Files record actual trajectory and action samples, and the interpolation in `lap_time_s` can differ slightly from the terminal CSV timestamp. [Viewer instructions](../viewer/README.md)

```powershell
$python = '.\.venv\Scripts\python.exe'
$run = 'outputs/training/milestone7'
$actor = "$run/bc-recovery/checkpoints/bc-best-epoch-135"
$selected = "$run/bc-dagger-2/checkpoints/bc-best-epoch-004"

# Refit the successful recovery clone using the existing datasets.
& $python -m scripts.train_imitation --data "$run/demonstrations" "$run/dagger-round-1" "$run/recovery-perturbed-expert" --output-dir "$run/bc-recovery-reproduction" --device cpu --epochs 140 --patience 28 --checkpoint-every 35 --recovery-normalization

# Start longer independent PPO experiments from the same cloned actor.
& $python -m scripts.train_agent --config configs/training/spa_milestone7_ppo_progress.toml --initialize-actor $actor --timesteps 200000 --output-dir "$run/ppo-progress-200k"
& $python -m scripts.train_agent --config configs/training/spa_milestone7_ppo_legacy.toml --initialize-actor $actor --timesteps 200000 --output-dir "$run/ppo-legacy-200k"

# Continue the completed progress-v1 optimizer and environment schedule.
& $python -m scripts.train_agent --resume "$run/ppo-progress/checkpoints/final-000000051200" --timesteps 200000 --output-dir "$run/ppo-progress-resume-200k"

# View actual scalar histories from supervised and reinforcement learning runs.
& $python -m tensorboard.main --logdir $run
```

The completed 200k command used `--config configs/training/spa_milestone7_ppo_progress.toml --initialize-actor $selected --timesteps 200000 --output-dir "$run/ppo-dagger-2-progress-200k"`. Its default replay is [seed 1171](../outputs/training/milestone7/evaluation/dagger-ppo-200k-final/seed_1171.csv).

## Remaining limitations and next controlled experiments

The 200k improvement is about 0.54% on the matched development medians. Ten starts on one circuit and one training seed leave uncertainty about robustness. The 200k checkpoint used higher tyre utilization and slightly more lateral deviation, reached full rear utilization in one diagnostic section, and still trailed the controller at seed 3105. The training reward optimizes discounted progress over random sections, so it only approximates a safe full-lap time objective. Provisional geometry, dry calibration and the existing observation preview bound the interpretation.

1. Freeze a clean source revision, evaluation protocol and artifact fingerprints. Compare the 200k checkpoint, the DAgger 2 parent and the conventional controller on newly specified starts, including fixed perturbations in speed, lateral position and heading. Retain the original five reserved starts as prior evidence and record any new reserved suite before candidate selection.
2. Use paired seeds, identical DAgger 2 initialization and equal interaction budgets to compare 1,200 m randomized sections against one longer horizon. Hold reward, discount, normalization and optimizer settings fixed in the horizon comparison. Make completion and projection validity the first gates, then compare paired lap and sector times, minimum clearance, peak tyre use and saturation duration.
3. Test one reward change at the winning horizon only if sector traces identify a repeatable limitation. Compare the existing reward with a clearance or sustained-slip penalty using the same seeds and budgets. For at least five independent training seeds, publish paired lap deltas and uncertainty across training seeds alongside completion rates. This separates evidence for a speed gain from a reduction in the margin for recovery.
