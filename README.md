# FormulaRL

FormulaRL is a Python racing simulator and reinforcement learning project built
around Spa-Francorchamps. It follows a racing lap from position telemetry to a
continuous track model, a calibrated vehicle, a numerical driver and a learned
policy. A Three.js viewer replays the resulting trajectories.

The main research question is how much a learned driver can improve on a
planned racing line while retaining control from unfamiliar starting states.

## Development results

The drivers below used the same provisional circuit and vehicle. Each completed
ten development laps and sixteen development sections. Times include the launch
from the prescribed start and the interpolated finish crossing.

| Driver | Median lap | Input plan |
| --- | ---: | --- |
| Selected PPO, step 12,976,128 | 132.800 s | Original M10B |
| Numerical controller with smoothed preview | 133.063 s | M13C |
| Original numerical controller | 133.566 s | Original M10B |
| Imitation policy after two DAgger rounds | 133.780 s | Original M10B |

The selected PPO remains the learned development baseline. In a separate
seven-section recovery screen it completed five cases. Substituting a faster
target profile and fine-tuning the policy both failed to resolve the two
Les Combes failures. The numerical driver with smoothed preview completed
seven cases and remains an experimental reference pending independent qualification.

These results describe a simulator with partially inferred road boundaries.
They do not estimate real Formula 1 lap times or establish generalization to
other circuits. See [research results](docs/research_results.md) for paired
comparisons, rejected experiments and uncertainty.

## Quick start

Use Python 3.11 or later. Run the following PowerShell commands from the
repository root. On Linux or macOS use the corresponding executables under
`.venv/bin/`.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -e ".[dev,rl]"
```

The analytical circuits work without downloaded telemetry, Spa geometry or a
trained policy. This example creates a circular track, resets the environment
and inspects one control interval.

```python
from formularl.training_config import load_config, make_driving_env

config = load_config("configs/training/ppo_smoke.toml")
env = make_driving_env(config)
try:
    observation, info = env.reset(seed=1171)
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)
    print(observation.shape, reward, terminated, truncated)
finally:
    env.close()
```

For a short local PPO run, choose an unused output directory. The supplied
smoke configuration requests 4,096 environment steps.

```powershell
& $python -m scripts.train_agent --config configs/training/ppo_smoke.toml --output-dir outputs/training/example
& $python -m scripts.evaluate_agent --checkpoint outputs/training/example/checkpoints/final-000000004096 --split holdout --output-dir outputs/training/example-eval
```

## Working with Spa

The Spa workflow uses additional geographic dependencies and locally acquired
data. The repository excludes raw data, generated road meshes, demonstration
archives, checkpoints and replay exports. The [reproduction guide](docs/reproducibility.md)
describes the acquisition sequence and the files required to evaluate a saved policy.

The simulation uses a dynamic bicycle with combined tyre forces, aerodynamic
loads, pitch transfer and varying road geometry. A controller or policy supplies
steering and a signed pedal every 50 ms. The same environment records both kinds
of driver for comparison.

With local geometry and a validation replay available, install Node.js 22.12+
within the 22 series or Node.js 24 and run the viewer in a WebGL 2 browser.

```powershell
& $python -m pip install -e ".[geo]"
& $python -m scripts.export_spa_viewer
npm.cmd --prefix viewer ci --no-audit --no-fund
.\scripts\launch_spa_viewer.cmd
```

The [viewer guide](viewer/README.md) covers alternative exports, cameras,
recording and source attribution. The browser reads recorded samples.
Simulation and policy inference run in Python.

## Project guide

| Document | What it covers |
| --- | --- |
| [Architecture](docs/architecture.md) | Software boundaries, data flow and artifact contracts |
| [Track reconstruction](docs/track_reconstruction.md) | Periodic geometry, independent source checks and coverage |
| [Vehicle dynamics](docs/vehicle_dynamics.md) | Force assumptions, numerical integration and calibration |
| [Reinforcement learning](docs/reinforcement_learning.md) | Observations, imitation, PPO, SAC and evaluation |
| [Research results](docs/research_results.md) | Development comparisons and limitations |
| [Reproducibility](docs/reproducibility.md) | Data access, commands, checkpoint lineage and verification |

The geometry uses telemetry and independent evidence from different dates.
Service public de Wallonie data and OpenStreetMap contributions retain their
source terms. See the [source inventory](docs/track_reconstruction.md#public-sources)
before redistributing any derived assets.
