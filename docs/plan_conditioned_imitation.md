# Plan-conditioned imitation learning

Use the 14 m/s² unpaced braking challenger as the development reference for feature design. It led the matched development comparisons, and its covered steering regressions against the conventional and guarded experts still block promotion. Pace-280 remains the frozen, blocked verification candidate. Qualified teacher collection and learning require a development-accepted and independently qualified expert with a frozen racing plan, profile and reserve setting. An explicitly experimental opt-in can use separately pinned development evidence without claiming qualification. [Milestone 10B closeout](milestone10b_racing_line.md#steering-review-and-expert-selection)

## Plan-conditioned observations

`spa-v1` supplies body velocity, yaw rate, applied steering, lateral offset and heading relative to the centerline, physical left and right CG clearance, and centerline geometry and surface preview. It omits the optimized line offset, planned heading and curvature, target speeds and upcoming changes in target speed. The same geometry can support several lines or ceilings. Lap progress depends on the reset position, and the current imitation fit masks it. A speed or braking target inferred from a centerline-only input therefore depends on the model resolving station and plan identity indirectly. [Current observation fields](../formularl/driving_env.py) · [Imitation fit](../formularl/imitation.py)

**`spa-plan-v1`** is an opt-in schema that keeps the 38-value `spa-v1` prefix and appends the following fields.

| Group | Proposed inputs |
| --- | --- |
| Current tracking state | Planned signed offset relative to the centerline, signed car-to-line lateral error, sine and cosine of vehicle heading error relative to the planned tangent, planned curvature and target speed |
| Current speed demand | Target minus measured tangential speed and signed planned segment acceleration, with acceleration and braking sharing the same signed channel |
| Plan preview | Relative line offsets, planned heading relative to the current planned tangent, planned curvature and target speed at 15, 35, 70, 120, 180, 260 and 360 m ahead in circuit station |
| Clearance | Keep measured left/right CG clearance in the prefix. Include planned left/right clearance to the frozen provisional boundaries at the current and preview stations. |

Use the same periodic interpolation and projected station the expert sees. Preview speed changes and signed planned acceleration expose braking intent without requiring a future action label. The longer preview covers approximately 300 m of braking from about 87 m/s to 25 m/s at nominal −12 m/s², with extra distance for grade, grip and acquisition. The encoding and normalization are specified below. For a first version, keep the calibrated physical state and action schema intact, including the applied steering already in the prefix.

The fixed plan and its hash must be available at inference with the same station and geometry, so these features do not depend on access to telemetry from the teacher's future rollout. Bind the plan, observation schema, geometry, vehicle, expert settings and reserve flag to datasets and checkpoints. Existing `spa-v1` environments, normalizers and checkpoints continue through their own paths. A bridge from an existing actor would require explicit weight transfer into a new input layer with deliberate initialization of the appended channels and a fresh audit of normalization.

First implement the observation contract and a focused archive-based test. Use pre-action states from the archived [seam screening replay](../outputs/training/experiments/m10b-braking/screen/seed_914140016.csv) and [fastest development replay](../outputs/training/experiments/m10b-braking/development/seed_2103.csv) with the pinned plan. Check seam wrap, the sign of a braking target, deterministic field order and the original `spa-v1` prefix. This can be done without collecting new labels or driving a reserved start.

## Collection and splits

1. Extend the existing Spa demonstration collector to pass the frozen plan to each `SpaController` worker and to compute the plan-conditioned observation from each pre-action pose. Log the expert's actual guarded action, executed action, teacher-use flag, station, tracking error, saturation, projection status and outcome. Keep unguarded requested throttle as provenance telemetry if useful for analysis. Test that offline reconstruction matches plan-derived inputs at the seam and near braking transitions.
2. Preassign training, supervised validation and closed-loop development starts by **episode**, with disjoint seeds and starts. Spread coverage across nominal laps, randomized stations, and task sections. Reserve complete episode families and local perturbation groups across splits to prevent nearly identical traces from inflating validation scores. Keep the numerical expert's independent suite out of collection and tuning, and reserve a separate independent suite for the eventual learned policy.
3. Use a small nominal set plus stratified acquisition and recovery first. A reasonable initial budget is eight nominal training laps, four separate validation laps and about two dozen section episodes, tracked by actual decisions and time rather than quotas alone. Include unseen low-speed starts, small positive and negative cross-track and heading errors, and high-speed entries into the braking zone where resets remain in the supported domain. Cover both seam-side starts, Les Combes acquisition, the chicane and the approach corridors where steering regressions were found. Pilot the teacher on each perturbation family before accepting its labels for training. Preserve any failed recovery in the telemetry and require a supported state and usable teacher action before including it in training.

## Fit and correct

- Train a plan-conditioned behavior clone on the guarded teacher actions. Compare to a matched `spa-v1` ablation against the same episodes and training budget if useful for testing whether the extra inputs resolve aliasing. Track steering and pedal errors by speed, curvature, braking, saturation and approach family, and monitor held-out action trajectories instead of relying on one aggregate loss.
- Use the experiment runner for collection and artifact validation, one bounded fit, checkpoint selection on validation, staged section screening, recovery and braking regressions, and full development evaluation with matched-seed pace and steering-quality reports. Pin plan and normalization manifests, save split definitions and checkpoint hashes, and reuse verified outputs. Decide in advance whether deployment applies the teacher's rear reserve as an explicit action shield or asks the policy to reproduce the guarded pedal directly. Treat these as distinct settings that require their own evaluation.
- Add corrective collection only after identifying repeatable clone failures. Start the learned policy from the predefined development perturbations. Trigger teacher intervention early from line error, yaw/slip, clearance or tyre demand while the teacher can still recover. Store expert labels on learner-visited states and avoid adding repeated instances of one failed seed merely to pass its regression. Compare the corrective fit against its frozen parent using the same closed-loop gates and disjoint validation episodes.

## Closed-loop qualification and PPO

Use quick acquisition and held-out section checks before full development laps. Require all completions, no invalid projections or unsupported physics, and review CG clearance, braking, reserve interventions, plan tracking and matched high-frequency steering and yaw. Report coverage against both the numerical expert and the learned-policy reference at comparable speeds and stations. Apply the established steering review threshold and leave insufficient overlap inconclusive. Prespecify the permitted pace delta to the qualified numerical expert before running the learner gates. Freeze the final candidate and evaluate it once on a fresh independent suite.

Once an imitation actor qualifies, use it for an optional bounded PPO warm start with a matched frozen clone as the control. Preserve the plan, observation schema, normalizer and existing `progress-v1` reward for that first comparison. Compare section success and recovery before full-lap pace. Changes to values, reward, action shielding or observation preview should be separate controlled experiments with pinned plans and seeds.


## Milestone 11A manual handoff

### Observation encoding

The environment emits 97 float32 values in `spa-plan-v1`. Set `spa_plan_path` on a Spa config or pass `--spa-plan` to collection and imitation. The existing two normalized action channels are steering and signed pedal. At inference, the checkpoint supplies the plan path and verifies both the plan and its manifest hashes.

| Zero-based indexes | Order | Encoding |
| --- | --- | --- |
| 0?37 | Existing `spa-v1` | Existing scales and ordering |
| 38?41 | Plan offset, car-to-line lateral error, heading error sine, heading error cosine | Metres / 6 for offsets. Positive is left. Lateral error is car minus line projected onto the planned horizontal normal. Heading error is vehicle minus line tangent. |
| 42?45 | Planned curvature, target speed, speed error, segment acceleration | Signed curvature / 0.02 m??, speed / 80 m/s, target minus horizontal velocity projected onto the planned tangent / 80 m/s, signed acceleration / 15 m/s?. Negative means braking. |
| 46?47 | Plan left and right boundary clearance | Distance along the centreline normal in metres / 6, positive inside |
| 48?96 | Seven consecutive blocks at 15, 35, 70, 120, 180, 260 and 360 m | Within each block, future minus current plan offset / 6 m, sine and cosine of future minus current planned heading, curvature / 0.02 m??, target speed / 80 m/s, then left and right plan clearance / 6 m |

Preview uses the expert's projected circuit station and wraps over the circuit period. Speed interpolates squared speed before taking the square root. Acceleration uses the frozen plan's signed segment samples at the current station. The environment also retains measured CG clearances in the prefix. Behavioral cloning fits statistics using training decisions, masks episode progress and time remaining as before, and floors the normalized-input standard deviation of each appended channel at 0.02 in encoded units before standardization. The workflow below also enables the existing recovery floors for the original channels. Validation and inference use frozen statistics with the existing VecNormalize clip of 10.

### Readiness and validation

Run these commands from the repository root in PowerShell. The current qualification record should report that collection is blocked.

```powershell
$python = ".\.venv\Scripts\python.exe"
$config = "configs/training/spa_milestone7_ppo_progress.toml"
$plan = "outputs/training/experiments/m10b-braking/profile/unpaced/plan.npz"
$selection = "configs/experiments/spa_milestone10b_selection.json"
& $python -m pytest -q tests/test_surface_driving_env.py -k spa_plan_observation
& $python -m scripts.generate_demonstrations --config $config --spa-plan $plan --teacher-selection $selection --check-teacher
```

The observation test uses pre-action telemetry from the seam screen and the fastest development lap. At 6947.305 m the preview wraps and the encoded plan acceleration corresponds to +8.127 m/s?. At 2146.327 m the next action starts braking above 3% pedal and the plan calls for ?13.917 m/s?. Both states preserve the 38-value prefix exactly.

The 14 m/s? challenger ran a 133.565741 s median and a 132.089553 s fastest lap. It passed 7/7 screen sections, 10/10 development laps and 16/16 development sections. The review flags conventional 280 straights and transitions at 65+ m/s (+12.72% and +54.74% steering RMS). Against the guarded minimum-time archive, 65+ m/s straights, corners and transitions show +17.01%, +11.61% and +16.39% steering RMS, with +14.21% straight and +12.85% transition yaw RMS. Each exceeds the 10% limit at over 90% matched exposure. Coverage in the 55?65 m/s straight band remains inconclusive. [Milestone 10B steering review](milestone10b_racing_line.md#steering-review-and-expert-selection)

Start the follow-up with the covered 65+ m/s transition regression against conventional 280. Resolve it and the other flagged bands, then record a passing matched development review for a frozen candidate before driving a fresh independent suite. Use the existing selected-independent recipe as a template with fresh paths and pins. Preserve the historical pace-280 selection and its reserved protocol. Update `$plan` and `$selection` to the newly qualified candidate's files.

The collector and fitter consume the existing selection format. A reviewed record must have `status = "complete"`, both development pass flags true, and `independent.driven` and `independent.passed` true. Record the independent protocol, candidate `evaluation` and `reference_evaluation` under `independent`. The selection `fingerprints` map must hash those three files plus the selected plan, its manifest and expert settings. The readiness check binds these files to the candidate plan, vehicle profile, geometry and reserve setting. Its existing independent numeric gates require 10 laps and 6 sections completed, zero invalid projections, a median at most 143 s and a paired median at least 0.5 s faster than conventional. The reviewed pass records the steering, clearance and coverage decision. Collection rejects the independent suite's seeds.

### Experimental learning (not qualification)

For research only, use a separate selection record with `status = "experimental"`, development pace and completion evidence, explicit steering blockers, and an undriven independent protocol. The 14 m/s² unpaced braking challenger is the intended experimental teacher. Pin the archived screen, development and matched reference evaluations, their protocols, steering report, plan, plan manifest, expert settings, geometry and vehicle profile; verify the archived receipts before creating the record. The collector rechecks the 7/7 screen, 10/10 laps, 16/16 sections, zero invalid projections, valid terminal physics, median at most 143 s and nonpositive paired median against the previous unpaced run. It excludes all 16 independent protocol seeds even though the suite has not been driven. Preserve the existing pace-280 selection unchanged.

Use the separate record with `--teacher-selection` and add `--experimental-teacher` to both the readiness/collection command and the imitation-fit command below. The dataset, fit summary and checkpoint metadata record the experimental mode and steering limitations. Without the explicit switch, experimental selection and datasets remain blocked. Keep experimental outputs in a separate run directory; neither the teacher nor the trained policy is promoted by this workflow. The qualified path and independent gates are unchanged. Evaluate the experimental learner on development cases only until it has its own passing review and fresh independent protocol.

### Collect, fit and evaluate after readiness passes

Start with two workers, 12 laps (8 train and 4 validation), and 24 short acquisition sections. Generated sections assign each focus-station family to one split. Successful episodes supply the eligible decisions. Failed episodes remain in telemetry. Review split coverage, supported-state outcomes and steering/pedal saturation before fitting. For high-speed acquisition, pilot the intended starts first using the existing `--scenarios` option and keep that protocol separate from validation and both independent suites.

```powershell
$run = "outputs/training/milestone11a"
& $python -m scripts.generate_demonstrations --config $config --spa-plan $plan --teacher-selection $selection --seed 11101 --workers 2 --laps 12 --sections-per-station 3 --profile-section-starts --output-dir "$run/demonstrations"
& $python -m scripts.train_imitation --config $config --spa-plan $plan --data "$run/demonstrations" --output-dir "$run/bc" --epochs 30 --patience 7 --batch-size 512 --device cpu --recovery-normalization --checkpoint-every 0
$best = (Get-Content "$run/bc/summary.json" -Raw | ConvertFrom-Json).best_checkpoint
& $python -m scripts.evaluate_agent --checkpoint "$run/bc/$best" --scenarios configs/training/spa_milestone10b_development.toml --scenario ppo-development-2103 les-combes-bruxelles archived-kemmel chicane-approach-through-seam --output-dir "$run/evaluation"
.\scripts\launch_spa_viewer.cmd
```

In the viewer choose **Open replay CSV** and open `outputs/training/milestone11a/evaluation/seed_2103.csv` for the full-lap attempt, or open a section replay using the seed listed in `evaluation.json`. The learned actor predicts the guarded teacher pedal directly.

- `demonstrations/decisions.npz` and `manifest.json` should record the correct plan and manifest hashes, disjoint episode masks with usable decisions in each split, the guarded and executed actions, and the final outcome for each episode.
- `bc/summary.json` and `learning_curves.json` should give finite validation loss and steering, pedal and braking errors. Retain the selected and final checkpoint bundles with model, serialized optimizer, normalizer and provenance. The existing BC command supports actor initialization from a checkpoint. Continuing an interrupted BC fit with its exact epoch and early-stopping state is outside the current CLI.
- `evaluation/evaluation.json`, `track.csv` and the four `seed_*.csv` files are the initial closed-loop evidence. Look for 3/3 sections and 1/1 lap completed, zero invalid projections and unsupported physics outcomes, and usable clearance, line tracking and braking traces. Use this subset for development screening.
- Keep periodic BC checkpoints disabled and use fresh output directories for new attempts. Use the existing `scripts.manage_artifacts` planning tool within its supported scope. [Milestone 10B retention policy](milestone10b_racing_line.md#artifact-retention)
