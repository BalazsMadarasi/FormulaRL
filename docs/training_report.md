# Milestone 5 reinforcement learning

| Task | Delivered |
| --- | --- |
| 14A | Typed TOML presets, seeded runs, and run and source provenance |
| 14B | Scripted physical and projection probes on both circuits, discount selection |
| 14C | PPO and SAC training CLI with CPU/CUDA and Windows-safe vector workers |
| 14D | TensorBoard experiment metrics and opt-in Sentry operations |
| 14E | Portable checkpoints, replay and normalization resumption, independent evaluation |
| 14F | Local CPU/CUDA/worker measurements and a Kaggle procedure |
| 14G | Completed smoke, circle, and bounded representative experiments with evaluation artifacts |

## Training architecture

`scripts.train_agent` reads a small TOML file into frozen dataclasses and
builds the existing Gymnasium environment with the selected analytical
circuit and vehicle profile. SB3 runs PPO or SAC with two hidden layers of
64 units. PyTorch handles the policy and optimization, while the bicycle
model and projection run on the CPU. The calibrated profile retains its
600 kW wheel power, 8 m/s dynamic speed floor, CG track limits, 10 ms
integration, and 50 ms control interval. RL policies receive only the
observation vector. The conventional controller is an evaluation baseline.

The presets under `configs/training/` cover PPO smoke, SAC smoke, circle,
and representative circuit. They use training seed 1171 and randomized
moving starts from the public environment. Workers receive consecutive
distinct seeds. Development evaluates seeds 2101 through 2103 and holdout
uses 3101 through 3105. Both use the same supported random-start range.
The holdout measures sensitivity to different starts on the same circuit.
It gives no estimate of transfer to unseen geometry.

Runs record effective settings, seeds, device, Python and package versions,
CPU/GPU/RAM, Git revision and dirty status, and source/profile hashes in
`metadata.json` and every checkpoint manifest. Each run has a new output
directory, with a run-local ignore rule for custom locations. Source hashes
identify the executed material when Git reports an uncommitted workspace.
Seeded configuration and optional PyTorch deterministic algorithms improve
reproducibility. Neural network results can vary across devices, software
versions and execution modes.

| Hyperparameter | PPO | SAC |
|---|---:|---:|
| Learning rate | 0.0003 | 0.0003 |
| Discount | 0.999 | 0.999 |
| Batch | 128 | 128 |
| Rollout or collection interval | 512 per worker | 4 vector steps |
| Optimization | 5 epochs per rollout | 1 gradient iteration per collection |
| Other | GAE 0.98, clip 0.2, initial policy std 0.2 | Replay 100,000, warmup 500, target update 0.005, learned entropy starting at 0.1 |

The small networks limit policy cost for the 16 observation and two action
features. PPO uses a smaller initial standard deviation because normalized
steering maps over the vehicle's full steering range. SAC's replay buffer is
bounded and serialized by default. Observation and reward normalization are
independently configurable and disabled in the benchmark and learning presets.

## Reward and discount

Let `p_t` denote signed net station progress after action `t`, `L` track
length, `T` the configured horizon, and `e_t` elapsed time. Each step earns
`p_t − p_(t−1) − (e_t − e_(t−1))` in metre-equivalent units. On a
failure it also pays `L + 25 + max(0, p_t) + (T − e_t)`. A completed
lap contributes `L` total progress and pays elapsed time. A timeout keeps
signed progress and pays the full time cost. There is no centreline or
speed-tracking term.

For a failed episode ending with positive progress at step `k`, discounting
leaves `(1−γ) Σ_(t<k) γ^t p_t` from the accumulated progress after the
discounted clawback. It also discounts the remaining terminal debit.
The effect depends on elapsed time and circuit length.

| Physical rollout | End, elapsed time | γ 0.99 | γ 0.995 | γ 0.999 |
| --- | --- | ---: | ---: | ---: |
| Circle controller | Lap, 17.92 s | 100.16 | 177.19 | 326.88 |
| Circle slow controller | Lap, 40.53 s | 47.89 | 91.50 | 253.14 |
| Circle crash after 95% progress | Off-track | 76.13 | 32.04 | −281.05 |
| Circle crash after 80% of time | Off-track, 37.18 s | 47.41 | 71.19 | −148.81 |
| Representative controller | Lap, 39.15 s | 117.60 | 243.03 | 702.98 |
| Representative slow controller | Timeout, 90.00 s | 47.92 | 93.07 | 378.90 |
| Representative crash after 95% progress | Off-track | 116.55 | 194.41 | −323.51 |
| Representative crash after 80% of time | Off-track, 73.28 s | 47.92 | 91.84 | −75.01 |

The one-step floor exit and off-track probes retained large negative
returns. Real backward seam crossings scored negative at all tested
discounts. Local projection rejected a remote jump and returned less than
`6e−12 m` of absolute net signed progress after 100 synthetic seam
oscillations on either circuit. Discounting that geometry-only sequence
gave a small positive contribution when the forward leg came first. The
projection test used prescribed poses and provides no evidence of a
physically reachable oscillating policy.

At 50 ms per action the approximate horizons `dt/(1−γ)` are 5, 10,
and 50 s. At 0.999 the scripted failures scored below the valid slow
comparisons on both circuits. PPO's GAE factor gives `γλ = 0.97902`,
so its advantage trace has an approximate 2.38 s horizon even with the
longer critic horizon. The initial runs use the original reward and 0.999
for both algorithms. Terminal debits can still be large relative to
single-step gains. The probes cover a finite set of behaviors.

```powershell
& $python -m scripts.probe_training_reward
```

## Checkpoints and evaluation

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

```powershell
$python = ".\.venv\Scripts\python.exe"
& $python -m scripts.train_agent --config configs/training/ppo_smoke.toml
& $python -m scripts.train_agent --config configs/training/sac_smoke.toml
& $python -m scripts.train_agent --resume outputs/training/sac-smoke/checkpoints/final-000000004000 --device cuda --timesteps 6000 --output-dir outputs/training/sac-smoke-resumed
& $python -m scripts.evaluate_agent --checkpoint outputs/training/sac-smoke-resumed/checkpoints/final-000000006000 --device cpu --split development --output-dir outputs/training/evaluation/sac-resume-development
& $python -m scripts.evaluate_agent --config configs/training/circle.toml --baseline controller --split holdout --output-dir outputs/training/evaluation/circle-controller
```

Independent holdout baselines use the same seeded start definitions as
the learned policies. Use the SAC smoke preset to construct SAC's
untrained actor. A checkpoint or preset supplies the circuit, vehicle
and time horizon.

```powershell
& $python -m scripts.evaluate_agent --config configs/training/circle.toml --baseline random --split holdout --output-dir outputs/training/evaluation/circle-random
& $python -m scripts.evaluate_agent --config configs/training/circle.toml --baseline untrained --split holdout --output-dir outputs/training/evaluation/circle-untrained-ppo
& $python -m scripts.evaluate_agent --config configs/training/sac_smoke.toml --baseline untrained --split holdout --output-dir outputs/training/evaluation/circle-untrained-sac
& $python -m scripts.evaluate_agent --config configs/training/representative.toml --baseline controller --split holdout --output-dir outputs/training/evaluation/representative-controller
```

## TensorBoard and Sentry

```powershell
& $python -m tensorboard.main --logdir outputs/training --host localhost
```

Open `http://localhost:6006`. SB3 records optimization and rollout metrics
and learning rates. FormulaRL adds rolling episode statistics over up to
100 episodes, per-outcome rates, valid lap times, progress, speed, lateral
error, tyre utilization, and vector and training throughput. Evaluation
aggregates use separate tags and a machine-readable history. The callback
aggregates at control and episode boundaries without writing physics
substep data. One SB3 PPO update is one epoch and each epoch uses a full
rollout's worth of minibatches. SAC's update counter counts gradient
iterations per network.

Sentry is optional. Install `.[rl,sentry]`, provide `SENTRY_DSN` in the
process environment, and pass `--sentry` or set `sentry = true` in TOML.
For example, set `SENTRY_TRACES_SAMPLE_RATE` to `0.05` to sample
initialization, training, checkpoint and evaluation transactions. Its
default of zero disables performance sampling. Use a project DSN from your
own Sentry settings and keep it outside configuration files. The explicit
parent-process client disables automatic integrations and session
tracking. Its filtered error events contain the operational phase,
exception type and selected stack locations. Normal driving terminations
remain episode metrics. The SDK was exercised with an in-memory transport
and without a DSN. [Sentry Python options](https://docs.sentry.io/platforms/python/configuration/options/)
· [Sentry data collection](https://docs.sentry.io/platforms/python/data-management/data-collected/)
· [Sentry transaction instrumentation](https://docs.sentry.io/platforms/python/tracing/instrumentation/custom-instrumentation/)

## Local benchmark

Eight fresh processes each trained for 4,096 aggregate steps. PPO used
1,024 transitions per flattened rollout with equal epochs and minibatches.
SAC used the same batch, four-transition collection interval and warmup on
CPU and CUDA. Bare vector stepping used 128 warmup and 1,024 timed
transitions. Training includes its first rollout and optimizer update.
Model, vector, and evaluation timing are separate. Tests used a Ryzen 7
4800H, 16 GiB RAM, RTX 3050 Ti Laptop GPU with 4 GiB VRAM, and NVIDIA
driver 621.47. The earlier tensor-only benchmark does not measure RL.
The benchmark JSON includes rollout time minus vector stepping time,
which covers inference, transition bookkeeping, and PPO advantage
estimation.

| Algorithm/device/vector | Bare steps/s | RL steps/s | Init s¹ | Optimize s² | Eval s | Resident peaks MiB³ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| PPO CPU 1 dummy | 820 | 448 | 3.25 | 0.74 | 0.24 | 762 |
| PPO CPU 2 dummy | 824 | 512 | 2.18 | 0.84 | 0.25 | 762 |
| PPO CPU 4 dummy | 821 | 614 | 2.34 | 0.78 | 0.25 | 763 |
| PPO CPU 2 spawn | 1,146 | 588 | 6.25 | 1.33 | 0.24 | 1,871 |
| PPO CPU 4 spawn | 1,943 | 1,008 | 7.08 | 0.80 | 0.22 | 2,977 |
| PPO CUDA 1 dummy | 703 | 182 | 3.06 | 2.77 | 0.41 | 1,517 |
| SAC CPU 1 dummy | 719 | 216 | 2.67 | 8.90 | 0.27 | 764 |
| SAC CUDA 1 dummy | 745 | 95 | 3.41 | 25.21 | 0.12 | 1,378 |

¹ Vector and model initialization, excluding imports before timed setup.
² Host wall time inside optimizer calls. The complete CUDA timing also
synchronizes before reading the training end time.
³ Sum of individual process peaks, which may occur at different times and
include shared pages. CUDA allocator peaks were 8.48 and 8.70 MiB allocated
for PPO and SAC, with 22 MiB reserved in each case. Driver allocations are
outside those allocator figures.

Four PPO CPU subprocesses gave 2.25× the one-environment learning
throughput in this matrix. Four dummy environments reduced inference
overhead but stepped the CPU dynamics serially. Use one CPU environment
for PPO smoke tests, four CPU subprocesses and one Torch thread for
sustained PPO, and one CPU environment for SAC. Eight workers were
outside the measured matrix. The short matrix has one execution per
case and does not establish hardware-independent rankings.

```powershell
& $python -m scripts.benchmark_training --timesteps 4096 --env-steps 1024 --output outputs/training/benchmark.json
```

## Smoke and resumption results

| Run | Actual cumulative steps | SB3 updates | Final development laps | Median progress |
| --- | ---: | ---: | ---: | ---: |
| PPO CPU smoke | 4,096 | 40 epochs, 160 minibatches | 0/3 | 8.44% |
| SAC CPU smoke | 4,000 | 875 iterations | 0/3 | 2.33% |
| SAC CUDA continuation | 6,000 | 1,375 iterations | 0/3 | 2.50% |

Both smoke runs finished, wrote TensorBoard events and loaded for
independent CPU evaluation. All 395 PPO and 907 SAC smoke scalar events
were finite. The SAC continuation restored replay and optimizer state
from the CPU checkpoint before adding 2,000 transitions and 500 gradient
iterations. Its CUDA-authored bundle loaded for independent evaluation
on CPU. Reading both SAC checkpoints on CPU confirmed 4,000 and 6,000
replay transitions, and Adam step counters of 875 and 1,375 for the
actor, critic, and learned temperature. In a focused test, a normalized PPO run requested 17
steps, published at 24, and resumed to 32. The loaded observation count
advanced and the evaluation transform stayed frozen.

The smoke manifests record the evaluator hash before Ruff wrapped one
error-message call. The plot script gained exploratory diagnostics after
the experiments. All substantive training sources other than that plot
script match their recorded hashes.

## Substantive circle learning

The PPO circle run used four spawned CPU workers. The flattened rollout
held 2,048 transitions. It collected 65,536 transitions and performed 160
epochs and 2,560 optimizer minibatches. Median development progress moved
from 6.1% at initialization to 19.1% at 28,672 steps and 64.2% at 32,768.
All eight evaluations from 36,864 steps onward completed 3/3 laps. The
final development checkpoint was also the best checkpoint by the stated
rule. Its three valid development lap times were 15.292, 15.382 and
16.113 s. Active learning took 63.5 s, and development evaluation took
20.1 s. The last 100 exploratory training episodes completed 10% of laps,
with 90% off-track and 56.9% mean progress. Frozen deterministic evaluation
measured a different action distribution. The representative experiment
started from a fresh policy after the circle passed the development
completion threshold.

The SAC circle run used one CPU worker. It collected 40,000 transitions
and performed 9,875 gradient iterations per network. It spent early
evaluations ending at the 8 m/s domain floor, completed one lap at
16,000 transitions, and failed all three starts again in later
evaluations. At 26,000 steps it reached 98.3% median progress with
zero valid laps. From 30,000 through 40,000, every development evaluation
completed 3/3 laps. The 36,000-step checkpoint ranked first with a
15.694 s median. The final median was 16.386 s. Active learning took
171.7 s, with 24.0 s of development evaluation. The final 100 exploratory
episodes contained 35% valid laps, 15% off-track exits and 50% low-speed
exits.

```powershell
& $python -m scripts.train_agent --config configs/training/circle.toml --n-envs 4 --vec-env subproc
& $python -m scripts.train_agent --config configs/training/sac_smoke.toml --timesteps 40000 --output-dir outputs/training/sac-circle
& $python -m scripts.train_agent --config configs/training/representative.toml --n-envs 4 --vec-env subproc
```

## Representative circuit

The fresh four-worker PPO run collected 49,152 transitions, 120 epochs,
and 1,920 optimizer minibatches. It completed no development laps.
Median progress peaked at 22.6% at 12,288 steps and ended at 21.0%.
Each evaluation after 8,192 steps recorded three off-track exits. The
circle policy demonstrated learning on constant curvature. The bounded
representative run leaves corner transitions and longer-horizon
generalization unresolved.

## Independent holdout

The five holdout seeds were used after development checkpoint selection.
All runs below used the calibrated vehicle and deterministic learned
actions, or the named baseline.

| Policy | Valid laps | Median lap s | Median progress | Outcomes |
| --- | ---: | ---: | ---: | --- |
| Circle random | 0/5 | — | 4.24% | 4 low-speed exits, 1 off-track |
| Circle untrained PPO | 0/5 | — | 6.48% | 5 off-track |
| Circle untrained SAC | 0/5 | — | 6.18% | 5 off-track |
| Circle controller | 5/5 | 17.906 | 100% | 5 valid laps |
| Circle PPO, selected and final 65,536 | 5/5 | 15.667 | 100% | 5 valid laps |
| Circle SAC, selected 36,000 | 5/5 | 15.664 | 100% | 5 valid laps |
| Circle SAC, final 40,000 | 5/5 | 16.259 | 100% | 5 valid laps |
| Representative controller | 5/5 | 39.135 | 100% | 5 valid laps |
| Representative PPO, selected 12,288 | 0/5 | — | 22.63% | 5 off-track |
| Representative PPO, final 49,152 | 0/5 | — | 21.16% | 5 off-track |

Circle PPO valid laps ranged from 15.298 to 16.111 s, and selected
SAC laps ranged from 15.597 to 15.842 s. The fastest measured speeds
were 122.21 and 110.16 km/h respectively. Mean RMS lateral offsets
were 0.673 and 2.343 m. Minimum observed boundary clearance was
4.325 and 1.853 m. Both had zero invalid projection steps. Selected
SAC reached rear tyre utilization 1.0 in each holdout episode. The
circle controller's five lap times ranged from 17.801 to 18.073 s.
These are paired scenario measurements from one training seed per
algorithm. PPO's plotted circle rollout accelerated through most of the lap.
SAC ran wider and reduced speed after its early peak. The selected and
final representative policies consistently crossed the outside of the
first bend at about 240 m and 225 m respectively. Their peak tyre
utilization stayed at or below 0.352, so those traces show a steering
failure with available tyre grip.

```powershell
& $python -m scripts.evaluate_agent --checkpoint outputs/training/ppo-circle/checkpoints/final-000000065536 --split holdout --output-dir outputs/training/evaluation/ppo-circle
& $python -m scripts.evaluate_agent --checkpoint outputs/training/sac-circle/checkpoints/periodic-000000036000 --split holdout --output-dir outputs/training/evaluation/sac-circle
& $python -m scripts.evaluate_agent --checkpoint outputs/training/sac-circle/checkpoints/final-000000040000 --split holdout --output-dir outputs/training/evaluation/sac-circle-final
& $python -m scripts.evaluate_agent --checkpoint outputs/training/ppo-representative/checkpoints/periodic-000000012288 --split holdout --output-dir outputs/training/evaluation/ppo-representative
& $python -m scripts.evaluate_agent --checkpoint outputs/training/ppo-representative/checkpoints/final-000000049152 --split holdout --output-dir outputs/training/evaluation/ppo-representative-final
```

## Local artifacts

- [Circle learning curves](../outputs/training/plots/circle/learning_curves.png)
  and [exploratory training diagnostics](../outputs/training/plots/circle/training_diagnostics.png).
- [Circle trajectories](../outputs/training/plots/circle/trajectories_circle.png)
  and [representative trajectories](../outputs/training/plots/representative/trajectories_representative.png).
  The plots choose the median successful lap time and median incomplete
  progress within each plotted policy's holdout results.
- [CPU and CUDA comparison](../outputs/training/plots/smoke/benchmark_comparison.png),
  [benchmark measurements](../outputs/training/benchmark.json),
  [discounted reward probes](../outputs/training/reward_probes.json), and
  [checkpoint verification](../outputs/training/checkpoint_verification.json).
- `outputs/training/evaluation/` contains the independent JSON reports,
  per-seed trajectory CSVs and track boundaries. The training directories
  hold `metadata.json`, `summary.json`, evaluation histories, model bundles
  and TensorBoard events. Each plot directory also holds the underlying CSV
  series, including decoded TensorBoard scalars and finiteness counts.

```powershell
& $python -m scripts.plot_training --run PPO outputs/training/ppo-smoke --run SAC outputs/training/sac-smoke --run "SAC resume" outputs/training/sac-smoke-resumed --benchmark outputs/training/benchmark.json --output-dir outputs/training/plots/smoke
& $python -m scripts.plot_training --run PPO outputs/training/ppo-circle --run SAC outputs/training/sac-circle --evaluation "Conventional controller" outputs/training/evaluation/circle-controller --evaluation "Random policy" outputs/training/evaluation/circle-random --evaluation "PPO selected and final" outputs/training/evaluation/ppo-circle --evaluation "SAC selected" outputs/training/evaluation/sac-circle --evaluation "SAC final" outputs/training/evaluation/sac-circle-final --output-dir outputs/training/plots/circle
& $python -m scripts.plot_training --run PPO outputs/training/ppo-representative --evaluation "Conventional controller" outputs/training/evaluation/representative-controller --evaluation "PPO selected" outputs/training/evaluation/ppo-representative --evaluation "PPO final" outputs/training/evaluation/ppo-representative-final --output-dir outputs/training/plots/representative
```

## Verification and handover

- The original 93 tests passed before implementation and all 98 tests
  passed afterward. Ruff lint and formatting, `pip check` and Git
  whitespace checks passed.
- All 852 entries in the prior scientific protection manifest matched
  their SHA-256 digests. The vehicle model, analytical geometry, controller,
  parameter TOMLs and frozen Spa data retain their original contents.
- Run outputs, TensorBoard events, checkpoints and per-seed rollout CSVs
  are Git-ignored. The five added tests cover PPO
  checkpoint resume with normalization, seeded evaluation exports,
  frozen normalization and selection, and the optional operational layer.
- All 9,826 decoded TensorBoard scalars were finite, including 2,620
  optimization scalars. All six final policy parameter checks passed.
- Benchmark and training subprocess times totaled 663 s,
  including initialization, requested learning, checkpointing and
  in-training evaluation. Standalone evaluations and reward probes were
  also bounded within the 20-minute budget.

Suggested commit groups

1. Core configuration, training, checkpointing, evaluation and observability
   under `formularl/`, with the CLIs, presets, tests and packaging changes.
2. Benchmark, discounted reward probe and plot reproduction scripts.
3. README, measured report and the persistent progress checkpoint.

For the next stage, run independent training seeds before interpreting
lap-time differences. Use the representative failure traces to choose
a bounded curriculum with gradually varying curvature and valid
moving starts. Evaluate transfer to the unchanged representative
circuit, and track completion and proximity to the track limits alongside
lap time. Keep the 8 m/s domain and physical force checks active.

## Longer local runs

Each command uses a new output directory. Set `--seed` for independent
training replicates and retain the same development and holdout definitions.

```powershell
& $python -m scripts.train_agent --config configs/training/circle.toml --device cpu --n-envs 4 --vec-env subproc --timesteps 262144 --output-dir outputs/training/ppo-circle-long-1171
& $python -m scripts.train_agent --config configs/training/circle.toml --algorithm sac --device cpu --timesteps 120000 --output-dir outputs/training/sac-circle-long-1171
& $python -m scripts.train_agent --config configs/training/representative.toml --device cpu --n-envs 4 --vec-env subproc --timesteps 262144 --output-dir outputs/training/ppo-representative-long-1171
```

## Kaggle execution

Use the same source revision and settings. Upload a source archive as a
private Kaggle dataset and attach it to the notebook. The archive only needs
`formularl/`, `scripts/`, `configs/`, `README.md`, and `pyproject.toml`.
Unpack the source into a writable directory such as
`/kaggle/working/FormulaRL`. Select a GPU accelerator for CUDA testing
and run `nvidia-smi`. Install from the checkout using the notebook's
compatible PyTorch build. Keep the notebook working directory at the
checkout root and invoke the module in a child process so spawn can import
a guarded entry point. [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks)
· [Kaggle Python images](https://github.com/Kaggle/docker-python)

```bash
python -m zipfile -e /kaggle/input/formularl-source/formularl.zip /kaggle/working/FormulaRL
cd /kaggle/working/FormulaRL
python -m pip install ".[rl]"
python -m pip check
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
python -m scripts.train_agent --config configs/training/sac_smoke.toml --device cuda --output-dir /kaggle/working/rl-run
```

Save a notebook version to persist `/kaggle/working/rl-run` as notebook
output. Download through the Output panel or use
`kaggle kernels output OWNER/NOTEBOOK -p ./kaggle-output`. To continue
in a later notebook, attach the prior output or upload the complete
checkpoint as a private input dataset. Point `--resume` at its bundle
directory, select a larger total than the manifest's actual timestep and
write to a new directory under `/kaggle/working`. [Kaggle CLI kernel commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)

```bash
python -m scripts.train_agent --resume /kaggle/input/PREVIOUS_RUN/rl-run/checkpoints/final-000000004000 --device cuda --timesteps 100000 --output-dir /kaggle/working/rl-continuation
```

Portability is implemented and the same bundle can load on either local
device. Kaggle execution remains unverified. Its Python environment, GPU,
CPU quota, and runtime limits can differ from this workstation.
