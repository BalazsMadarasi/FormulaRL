# Reinforcement learning

The environment exposes two continuous controls. Positive steering turns
left. Positive pedal applies throttle and negative pedal applies braking.
A numerical expert and a learned actor use the same actuator and road model.

## Episode and observation contract

`FormulaDrivingEnv(track=SpaTrack.load())` uses the ordinary float32 Box
actions `[steer, signed_pedal]` in [−1, 1], 50 ms control and five 10 ms
substeps. Reset defaults to a 15 m/s moving start and a 300 s Spa horizon.
Use `start_station_m` for a fixed origin, `randomize_station=True` for a
seeded draw across the circuit, `randomize=True` for modest pose and speed
perturbations, or `section_length_m` for bounded sections. A full lap ends
at one valid forward period from the chosen origin, while section completion
records a section time and zero laps. Points outside either asymmetric
boundary terminate on the CG limit. Backward station motion subtracts
signed progress. Time-limit expiration truncates. The finish time uses a
substep crossing interpolation, while export states retain accepted
endpoints. The default's last recorded endpoint is at 200.610 s.

`analytical-v1` retains the 16 original features and existing circle and
representative checkpoint behavior. `spa-v1` has 38 features. It preserves
the original prefix, including horizontal curvature at 0, 15, 35, 70 and
120 m. It adds curvature at 180 and 260 m with the same divisor 0.02 m⁻¹.
At 0, 30, 90 and 180 m the added surface channels are grade slope, tangent
normal curvature, horizontal crossfall and both signed boundary offsets,
scaled by 0.15, 0.01 m⁻¹, 0.08 and 6 m per offset. Current clearances and
lateral error in the prefix are scaled by half the local width. Progress
uses the episode distance as its normalization. These previews give policy
inputs for both corner braking and changing vertical support.
Checkpoint metadata identifies the observation schema, and Spa checkpoints
also bind to the geometry hash. Resume checks settings and the artifact.
Model-space comparisons reject incompatible SB3 evaluation policies.

### Observation encoding

The environment emits 97 float32 values in `spa-plan-v1`. Set `spa_plan_path` on a Spa config or pass `--spa-plan` to collection and imitation. The existing two normalized action channels are steering and signed pedal. At inference, the checkpoint supplies the plan path and verifies both the plan and its manifest hashes.

| Zero-based indexes | Order | Encoding |
| --- | --- | --- |
| 0–37 | Existing `spa-v1` | Existing scales and ordering |
| 38–41 | Plan offset, car-to-line lateral error, heading error sine, heading error cosine | Metres / 6 for offsets. Positive is left. Lateral error is car minus line projected onto the planned horizontal normal. Heading error is vehicle minus line tangent. |
| 42–45 | Planned curvature, target speed, speed error, segment acceleration | Signed curvature / 0.02 m⁻¹, speed / 80 m/s, target minus horizontal velocity projected onto the planned tangent / 80 m/s, signed acceleration / 15 m/s². Negative means braking. |
| 46–47 | Plan left and right boundary clearance | Distance along the centreline normal in metres / 6, positive inside |
| 48–96 | Seven consecutive blocks at 15, 35, 70, 120, 180, 260 and 360 m | Within each block, future minus current plan offset / 6 m, sine and cosine of future minus current planned heading, curvature / 0.02 m⁻¹, target speed / 80 m/s, then left and right plan clearance / 6 m |

Preview uses the expert's projected circuit station and wraps over the circuit period. Speed interpolates squared speed before taking the square root. Acceleration uses the frozen plan's signed segment samples at the current station. The environment also retains measured CG clearances in the prefix. Behavioral cloning fits statistics using training decisions, masks episode progress and time remaining as before, and floors the normalized-input standard deviation of each appended channel at 0.02 in encoded units before standardization. Validation and inference use frozen statistics with the existing VecNormalize clip of 10.

## Reward and optimization

The legacy reward measures signed progress less a time cost. On failure it
removes banked forward credit and charges the remaining horizon plus the
distance and failure debit. That end penalty has little influence many
discounted decisions before failure.

The selected PPO uses `progress-v1`. Its per-step reward is 0.1 times signed
progress in metres minus 0.5 times elapsed seconds, with a penalty of 5 for
failure or a bonus of 5 for completion. At a discount of 0.999 and 50 ms
per decision the geometric horizon is about 50 seconds. Section completion,
lap time and safety are reported separately from this reward.

[Training](../formularl/training.py) uses Stable Baselines3 PPO or SAC with
vectorized environments. PPO collects a rollout from each worker before
updating. SAC samples transitions from a replay buffer. Analytical smoke
configurations exercise each algorithm. The retained Spa PPO used four CPU
workers, 512 decisions per worker, batches of 256, two epochs per rollout,
GAE lambda 0.98, clipping 0.08 and a learning rate of 0.000002. Its 64 by 64
actor trained on randomized 2,500 m sections with a 300 s time limit.

## Imitation and initialization

[Collection](../scripts/generate_demonstrations.py) records pre-action
observations, teacher labels and executed controls separately. In a corrective
rollout the learner can reach states absent from an expert lap. An intervention
changes the executed action. It does not erase the distinction between the
learner state and the label. Inspect episode outcomes and training masks before
using an archive.

Keep training and validation episodes separate. The [imitation fit](../formularl/imitation.py)
uses weighted steering and pedal errors on the actor means. Supervised loss
can fall while the closed-loop driver becomes unstable. Compare held-out loss,
intervention counts and seeded driving outcomes separately.

[Limit distillation](../formularl/limit_imitation.py) instead labels every state
online while the learner drives a growing share of 512 vectorized cars. It needs
no archive and writes a normal PPO bundle for evaluation or initialization.
`vec_env = "batch"` selects the [vectorized Spa simulator](../formularl/batch_env.py)
for PPO. `plan_start_fraction` starts that share of episodes near planned speed.

Ordinary actor initialization copies compatible actor weights and preserves the
observation transform. A compatible critic can be initialized explicitly.
The new optimizer starts fresh. Resume restores an existing training run.
The historical moving-start checkpoints remain readable for evaluation.
Training or resuming that distribution is unsupported.

A qualified teacher requires both accepted development evidence and independent
verification. An experimental selection requires explicit opt-in and matching
fingerprints. The M13D record also binds the M13C plan and preview. Its
collection excludes screening, development and independent starts. Preserve
the distinction between experimental data and qualified demonstrations.

## Evaluation

Periodic requests use aggregate environment timesteps. The callback
publishes at optimizer boundaries, so a PPO checkpoint may be deferred to
the end of its full vector rollout. A final checkpoint follows the last
actual update. Each bundle contains `model.zip` with SB3 model and optimizer
state, a versioned manifest, and any enabled `normalization.pkl` or SAC
`replay_buffer.pkl`. A staging directory is renamed after all files
have been written. The loader checks the manifest, file sizes and model
counters. Keep whole bundles together and load only trusted bundles.

Resume uses a fresh environment reset and a cumulative timestep target.
CPU/CUDA and the vector backend can change. Environment count, algorithm,
seed, task, normalization and optimizer settings must match. Replay is
restored when saved. SB3 does not restore the live environment or all RNG
state, so continuation can diverge from an uninterrupted run. Resume
retains previous evaluation history and selects its best checkpoint
among bundles published by the continuation.

Independent evaluation uses deterministic learned actions in separate raw
environments and a frozen observation transform when applicable. It
reports raw rewards, progress, failure counts, valid lap times, speeds,
trajectory metrics, and accepted-physics diagnostics. Incomplete episodes
stay in the denominator. The development best checkpoint ranks completion
rate, fraction free of task failure, median progress, then lower median
completed lap time. All valid laps contribute to the median. Holdout seeds
are reserved for standalone evaluation.

Use the seven-section longitudinal screen before comparing development pace.
The development set contains ten laps and sixteen sections. A case must
complete its own goal with valid projection. Report the progress and terminal
outcome of failed cases, and leave the paired time difference undefined.
Compare only identical protocols, physical contexts, seeds and reset states.
A paired median is the median of per-start differences.

The quality analysis compares 2 Hz high-pass applied steering and yaw RMS
on common station and speed exposure. A band with less than 90% of reference
exposure is inconclusive. The M13D study required at least 20% lower steering
RMS on both 65+ m/s straights and transitions and limited covered yaw increases
to 5%. Its numerical comparison also checked tracking error, contact, clearance
and tyre use. Thresholds belong to the particular study.

`--transfer-plan` is an explicit evaluation-only override for a plan-conditioned
PPO checkpoint and a named scenario protocol. The loader verifies the source,
frozen observation normalization, identical non-profile arrays and matching
geometry, banking, vehicle and road context. The learned policy receives the
new targets without the numerical driver's preview smoothing or traction reserve.
The original checkpoint retains its original plan.

The [results](research_results.md) distinguish development performance from
independent qualification. Never use independent cases to select checkpoints,
tune acceptance thresholds or generate training examples.
