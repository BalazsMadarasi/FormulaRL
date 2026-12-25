# Reproducibility

Run commands from the repository root in PowerShell with Python 3.11 or later.
Use a fresh checkout for regeneration. Several preparation commands use fixed
local destinations. Never regenerate over frozen inputs or previous evaluations.

```powershell
python -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install -e ".[dev,geo,rl]"
& $python -m pip check
& $python -m ruff check formularl scripts tests
& $python -m ruff format --check formularl scripts tests
& $python -m pytest -q -k "not test_ppo_normalization_checkpoint_and_resume and not test_fresh_ppo_actor_initialization_keeps_observation_transform"
```

The two excluded integration tests perform PPO updates. Run the full suite
with `& $python -m pytest -q` when training is appropriate. The analytical
example in the [README](../README.md) does not require the geographic extras.

## Telemetry and frozen reference

The 2024 qualifying data came through FastF1. Uncached sessions may require
an F1 TV subscription and interactive [FastF1 authentication](https://github.com/theOehrly/Fast-F1/blob/main/docs/api_reference/accounts_auth.rst).
Use `--offline` on dataset preparation with a populated local cache.

```powershell
& $python -m scripts.prepare_dataset
& $python -m scripts.prepare_reconstruction
& $python -m scripts.reconstruct_baselines
& $python -m scripts.reconstruction_experiments coarse --workers 3
& $python -m scripts.reconstruction_experiments refine --anchor k12_h128_z2048 --workers 3
& $python -m scripts.reconstruction_experiments sensitivity --anchor k12_h128_z2048_balance --workers 3
```

Freeze the reconstruction-only rationale before opening withheld positions.
The original decision text is preserved between the selection markers in
[track reconstruction](track_reconstruction.md#selection-before-validation).
For a fresh study use your own decision based only on the training folds.

```powershell
$rationale = Read-Host "Path to the reconstruction-only rationale"
& $python -m scripts.export_reconstruction freeze --candidate k12_h128_z2048_balance --rationale-file $rationale
& $python -m scripts.export_reconstruction held-out
& $python -m scripts.plot_reconstruction
```

The fitted trajectory is `outputs/reconstruction/final/reference_path.json`.
Keep the frozen manifest and held-out evidence alongside it.

## Reproduce the local Spa analysis

Use the repository root. The acquisition AOI is 5.958°–5.979° E
and 50.426°–50.448° N. Source files stay in the ignored
`cache/independent/spa`. Derived analysis stays in `outputs/independent/spa`.
The commands assume the prepared and frozen artifacts described in the
[reconstruction report](track_reconstruction.md) are present. On other
platforms use the corresponding virtual environment executable.

```powershell
$spaPython = '.\.venv\Scripts\python.exe'
& $spaPython -m scripts.acquire_spa_spw
& $spaPython -m scripts.acquire_spa_osm
& $spaPython -m scripts.acquire_spa_dtm
& $spaPython -m scripts.acquire_spa_historical_ortho
```

The acquisition commands reuse valid manifest entries and need network
access for missing files. The DTM downloader fetches only intersecting
blocks from four pinned COG archive members. Preserve the current OSM
cache when reproducing the recorded result. The public current relation
can change. The archived Overpass query requests 29 July 2024 at 00:00 UTC.
Official elevation pixels depend on the exact registration coordinates.

```powershell
& $spaPython -m scripts.register_reference
& $spaPython -m scripts.register_reference --osm cache/independent/spa/osm_relation_284560_2024-07-29.osm --output outputs/independent/spa/registration_osm_2024
& $spaPython -m scripts.sample_spa_relief
& $spaPython -m scripts.verify_spa_sources
```

The remaining computations run offline.

```powershell
$spaDtm = Get-ChildItem cache/independent/spa -Filter 'spw_dtm_*.tif' | Sort-Object Name | ForEach-Object FullName
$spaOrtho2022 = Get-ChildItem cache/independent/spa -Filter 'orthophoto_2022_map_*.tif' | Sort-Object Name | ForEach-Object FullName
& $spaPython -m scripts.spa_length_audit
& $spaPython -m scripts.inspect_spa_ortho --section 985 1095 --section 1280 1420 --section 2900 3030 --section 3680 3970 --section 4620 4730 --section 4920 5030 --section 5400 5530 --section 6150 6260 --section 6800 6935 --section 6920 7120 --offset-m 22
& $spaPython -m scripts.inspect_spa_ortho --images $spaOrtho2022 --title 'SPW orthophoto, 18 April 2022' --section 990 1076 --section 1280 1420 --section 3725 3870 --section 4920 5030 --section 6840 6960 --output outputs/independent/spa/orthophoto_2022
& $spaPython -m scripts.reconstruct_spa_boundaries
& $spaPython -m scripts.audit_spa_boundary_conflict
& $spaPython -m scripts.compare_spa_elevation --dtm $spaDtm
& $spaPython -m scripts.compare_spa_relief_points
& $spaPython -m scripts.estimate_spa_historical_surface
& $spaPython -m scripts.plot_spa_coverage
```

## Manual source acquisition

1. Select **Téléchargement personnalisé** on the source's catalogue
   download tab. Supply the AOI above, Lambert 2008 (EPSG:3812), and
   LAS/LAZ for point data or GeoTIFF for height data. The portal sends the
   subset link by email. Save the original metadata and confirm that the
   heights are in DNG/Ostend. The tested provincial archive endpoint
   returned a full-file response to a range request. The Mapterhorn mirror supplies the bounded
   historical DTM clips used here. [SPW download workflow](https://geoportail.wallonie.be/telecharger) ·
   [LAZ source](https://geoportail.wallonie.be/catalogue/ab14b035-c9b0-4c79-a2b6-36811fca96a1.html) ·
   [DSM source](https://geoportail.wallonie.be/catalogue/5a4c28fe-d30c-493e-861e-a80ebc703b64.html) ·
   [Original RGB/NIR imagery](https://geoportail.wallonie.be/catalogue/a12b5915-e56e-4827-8e4c-1f774934a2b1.html)
2. The 50 m buffer of the provisionally registered lap intersects the
   following 15 LAZ tiles in `20kmN62E76`, about 488.14 MB by index.
   Use prefix `LIDAR_2021_2022_500m` and suffix `.laz` on each combination.
   All 24 AOI-intersecting tile footprints are in `lidar_tile_index.json`.

   | Northing index | Easting index |
   | --- | --- |
   | `N6250` | `E7630`, `E7635`, `E7640` |
   | `N6255` | `E7625`, `E7630`, `E7635`, `E7640` |
   | `N6260` | `E7630`, `E7635`, `E7640` |
   | `N6265` | `E7630`, `E7635`, `E7640` |
   | `N6270` | `E7630`, `E7635` |

Keep the original SPW delivery in `cache/independent/spa/lidar/` and the
tile index in its parent. Retain the delivery terms, original archive and
extracted metadata. Match the order bounds and checksums in the
[track source inventory](track_reconstruction.md#source-inventory-and-coverage).
For the historical deck and simulation build use the following order.

```powershell
& $spaPython -m scripts.inventory_spa_lidar
& $spaPython -m scripts.extract_spa_lidar_pavement
& $spaPython -m scripts.reconstruct_spa_lidar_surface
& $spaPython -m scripts.reconstruct_spa_boundaries --additional-picks configs/spa_september_boundary_extension.json --output outputs/independent/spa/lidar/september_boundaries
& $spaPython -m scripts.validate_spa_lidar
& $spaPython -m scripts.build_spa_simulation --output outputs/spa_simulation/spa_v1.npz
& $spaPython -m scripts.validate_spa_simulation --geometry outputs/spa_simulation/spa_v1.npz --output-dir outputs/spa_simulation/validation
```

`spa_v2.npz` adds the measured edges from 4340 to 5410 m. `spa_v1.npz` stays the
default, because older plans, checkpoints and experiments depend on it.

```powershell
& $spaPython -m scripts.reconstruct_spa_boundaries --additional-picks configs/spa_september_boundary_extension.json configs/spa_september_boundary_infill.json --output outputs/independent/spa/lidar/september_boundaries_v2
& $spaPython -m scripts.build_spa_simulation --paint-dir outputs/independent/spa/lidar/september_boundaries_v2 --output outputs/spa_simulation/spa_v2.npz
```

`spa_v3.npz` traces the remaining edges and adds the kerbs.

```powershell
& $spaPython -m scripts.reconstruct_spa_boundaries --additional-picks configs/spa_september_boundary_extension.json configs/spa_september_boundary_infill.json configs/spa_september_boundary_complete.json --output outputs/independent/spa/lidar/september_boundaries_v3
& $spaPython -m scripts.build_spa_simulation --trust-paint --kerbs configs/spa_september_boundary_complete.json --paint-dir outputs/independent/spa/lidar/september_boundaries_v3 --output outputs/spa_simulation/spa_v3.npz
```

`spa_v4.npz` keeps those edges and takes height, crossfall and kerb profiles from the
returns of the 2022 LiDAR flights.

```powershell
& $spaPython -m scripts.measure_spa_surface --geometry outputs/spa_simulation/spa_v3.npz
& $spaPython -m scripts.build_spa_simulation --trust-paint --kerbs configs/spa_september_boundary_complete.json --paint-dir outputs/independent/spa/lidar/september_boundaries_v3 --surface outputs/independent/spa/lidar/track_surface --output outputs/spa_simulation/spa_v4.npz
```

Validation runs numerical trajectories and can take time. The [viewer](../viewer/README.md)
uses the default validation CSV and the geometry manifest.

## Calibration

Run from the FormulaRL checkout with the existing virtual
environment and cached OpenF1 replies. Use fresh destinations for the
dataset and experiment. The freeze publishes its selected candidate name
and files. The exported Spa profile is byte-identical to the selected
freeze file. Omitting `--offline` allows the compiler to acquire only
missing public replies.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m scripts.prepare_calibration --source openf1 --offline --output outputs/calibration/reproduce_dataset
.\.venv\Scripts\python.exe -m scripts.calibrate_vehicle fit --dataset outputs/calibration/reproduce_dataset --output outputs/calibration/reproduce_fit
.\.venv\Scripts\python.exe -m scripts.validate_vehicle_dynamics --config outputs/calibration/reproduce_fit/power_shared_drag.toml --output outputs/calibration/reproduce_analytical
.\.venv\Scripts\python.exe -m scripts.calibrate_vehicle evaluate --dataset outputs/calibration/reproduce_dataset --output outputs/calibration/reproduce_fit
.\.venv\Scripts\python.exe -m scripts.plot_vehicle_calibration --experiment outputs/calibration/reproduce_fit --output outputs/calibration/reproduce_figures
```

## Selected learned checkpoint

Under `outputs/training/`, the original actor came from
`milestone11a-experimental/bc-dagger-round2/checkpoints/bc-best-epoch-901`.
Use the [low learning rate configuration](../configs/training/spa_milestone11b_ppo_low_lr.toml)
with the resolved run metadata. Its default 262,144 steps alone cannot
reproduce the selected policy. The cumulative targets were 2M, 10M and 20M.

| Run under `milestone11b/` | Checkpoint under `checkpoints/` | Role |
| --- | --- | --- |
| `ppo-plan-low-lr-2m` | `final-000002000896` | First resume parent |
| `ppo-plan-low-lr-10m` | `final-000010000384` | Second resume parent |
| `ppo-plan-low-lr-20m` | `periodic-000012976128` | Retained development selection |

Keep the full bundles, run metadata, episode histories and corresponding
`development/periodic-000012976128` evaluation. The original observation
transform is frozen. Verify the three selected bundle files against
[the E.1 pins](../configs/experiments/spa_milestone13e1_transfer.toml).
Load only trusted local checkpoints. To evaluate the selected policy on
development cases, use a fresh destination.

```powershell
$run = 'outputs/training/milestone11b/ppo-plan-low-lr-20m'
& $python -m scripts.evaluate_agent --checkpoint "$run/checkpoints/periodic-000012976128" --device cpu --scenarios configs/training/spa_milestone10b_development.toml --output-dir outputs/training/selected-recheck
```

## Limit driver

These commands need the generated Spa geometry and write to fresh directories.
Distillation takes about five minutes on a laptop GPU.

```powershell
& $python -m scripts.limit_driver plan --output-dir outputs/limit/plan
& $python -m scripts.limit_driver evaluate --scenarios configs/training/spa_milestone10b_development.toml --output-dir outputs/limit/development-95
& $python -m scripts.limit_driver distill --device cuda --output-dir outputs/limit/distilled
& $python -m scripts.evaluate_agent --checkpoint outputs/limit/distilled/checkpoints/distilled --scenarios configs/training/spa_limit_independent.toml --output-dir outputs/limit/distilled-independent
```

Optional PPO fine-tuning starts from the distilled actor. The configured 40
million steps take about 1.6 hours at the measured 7,000 steps per second.

```powershell
& $python -m scripts.train_agent --config configs/training/spa_limit.toml --initialize-actor outputs/limit/distilled/checkpoints/distilled
```

For the car fitted to cornering telemetry, repeat the steps with its own
configuration. The first command reproduces the comparison of both profiles.

```powershell
& $python -m scripts.fit_cornering --output outputs/limit/cornering-fit/selected.json
& $python -m scripts.limit_driver plan --config configs/training/spa_cornering.toml --output-dir outputs/limit/cornering/plan
& $python -m scripts.limit_driver distill --config configs/training/spa_cornering.toml --device cuda --output-dir outputs/limit/cornering/policy
& $python -m scripts.evaluate_agent --checkpoint outputs/limit/cornering/policy/checkpoints/distilled --scenarios configs/training/spa_limit_independent.toml --output-dir outputs/limit/cornering/policy-independent
```

`--drs` opens the rear wing in the measured zones. A plan is valid only for the
wing states it was made with, and the checkpoint records the setting.

```powershell
& $python -m scripts.limit_driver plan --drs --config configs/training/spa_cornering.toml --output-dir outputs/limit/climb/plan
& $python -m scripts.limit_driver distill --drs --config configs/training/spa_cornering.toml --spa-plan outputs/limit/climb/plan/tyre-95/plan.npz --device cuda --output-dir outputs/limit/climb/distilled
```

`--geometry` selects another track file. The plan and checkpoint record it. `--kerb-use`
lets the tyres pass a white line by that many metres where the track file lists a kerb.

```powershell
& $python -m scripts.limit_driver plan --drs --geometry outputs/spa_simulation/spa_v2.npz --config configs/training/spa_cornering.toml --output-dir outputs/limit/edges/plan
& $python -m scripts.limit_driver distill --drs --geometry outputs/spa_simulation/spa_v2.npz --config configs/training/spa_cornering.toml --spa-plan outputs/limit/edges/plan/tyre-95/plan.npz --device cuda --output-dir outputs/limit/edges/distilled
```

The driver of the flat, fully measured track. The last command compares it with
qualifying laps corner by corner.

```powershell
& $python -m scripts.limit_driver plan --drs --kerb-use 0.6 --geometry outputs/spa_simulation/spa_v3.npz --config configs/training/spa_cornering.toml --output-dir outputs/limit/measured/plan-kerb60
& $python -m scripts.limit_driver distill --drs --geometry outputs/spa_simulation/spa_v3.npz --config configs/training/spa_cornering.toml --spa-plan outputs/limit/measured/plan-kerb60/tyre-95/plan.npz --device cuda --output-dir outputs/limit/measured/distilled-lift
& $python -m scripts.evaluate_agent --checkpoint outputs/limit/measured/distilled-lift/checkpoints/distilled --scenarios configs/training/spa_measured_independent.toml --output-dir outputs/limit/measured/policy-lift/independent
& $python -m scripts.evaluate_agent --checkpoint outputs/limit/measured/distilled-lift/checkpoints/distilled --scenarios configs/training/spa_flying_lap.toml --output-dir outputs/limit/measured/policy-lift/flying-lap
& $python -m scripts.compare_telemetry --geometry outputs/spa_simulation/spa_v3.npz --lap policy=outputs/limit/measured/policy-lift/flying-lap/seed_1.csv --output-dir outputs/limit/measured/telemetry-policy-lift
```

The driver of the measured surface with the `banked` vehicle, trained on Spa only.

```powershell
& $python -m scripts.limit_driver plan --drs --kerb-use 0.6 --vehicle-profile banked --geometry outputs/spa_simulation/spa_v4.npz --config configs/training/spa_cornering.toml --output-dir outputs/limit/banked/plan-kerb60
& $python -m scripts.limit_driver distill --drs --vehicle-profile banked --geometry outputs/spa_simulation/spa_v4.npz --config configs/training/spa_cornering.toml --spa-plan outputs/limit/banked/plan-kerb60/tyre-95/plan.npz --device cuda --network 512 512 --start-speed-max 34 --output-dir outputs/limit/banked/distilled-95-large
& $python -m scripts.evaluate_agent --checkpoint outputs/limit/banked/distilled-95-large/checkpoints/distilled --scenarios configs/training/spa_flying_lap.toml --output-dir outputs/limit/banked/policy/flying-lap
& $python -m scripts.compare_telemetry --geometry outputs/spa_simulation/spa_v4.npz --lap learned=outputs/limit/banked/policy/flying-lap/seed_1.csv --output-dir outputs/limit/banked/telemetry-policy
```

Other circuits come from published centrelines and widths. `--positions` adds a CSV of
pooled laps with columns `lap,x,y,z` in metres and optionally `drs`. `--dtm` and `--osm`
add an elevation raster. `scripts.acquire_circuit` downloads both for a circuit of
`configs/circuits.toml`. No script downloads the TUM and OpenF1 files.

```powershell
& $python -m scripts.build_provisional_track --edges cache/independent/tum_tracks/Austin.csv --source "TUM racetrack database, Austin" --output outputs/other_tracks/tum/Austin.npz
& $python -m scripts.build_provisional_track --edges cache/independent/silverstone/tum_silverstone.csv --positions cache/independent/silverstone/openf1_2025_qualifying.csv --source "OpenF1 2025 British Grand Prix qualifying" --output outputs/other_tracks/silverstone_edges.npz
& $python -m scripts.limit_driver plan --drs --vehicle-profile banked --geometry outputs/other_tracks/tum/Austin.npz --config configs/training/spa_cornering.toml --output-dir outputs/other_tracks/tum/plans/Austin
```

The first general driver learns seven circuits in about 25 minutes. Repeat `--circuit` for
Hockenheim, Melbourne, Sakhir, SaoPaulo and Sepang. The next one, `multi12`, adds
Zandvoort, BrandsHatch, MoscowRaceway, Nuerburgring and Sochi, with `--n-envs 64
--iterations 105`, and takes about 55 minutes. Its evaluations use the last command below
with `--seed 20261224`. Reports are in `outputs/limit/banked/evidence/multi12`. The reports of
the adaptive driver, with the script and the commands that made them, are in
`outputs/limit/banked/evidence/adaptive`.

```powershell
& $python -m scripts.limit_driver distill --drs --vehicle-profile banked --geometry outputs/spa_simulation/spa_v4.npz --config configs/training/spa_cornering.toml --spa-plan outputs/limit/banked/plan-kerb60/tyre-95/plan.npz --circuit outputs/other_tracks/tum/Austin.npz outputs/other_tracks/tum/plans/Austin/tyre-95/plan.npz --device cuda --n-envs 128 --iterations 90 --network 512 512 --start-speed-max 34 --mirror --output-dir outputs/limit/banked/multi-95-mirror
& $python -m scripts.evaluate_random_starts --checkpoint outputs/limit/banked/multi-95-mirror/checkpoints/distilled --output outputs/limit/banked/evidence/Spa-mirror.json
& $python -m scripts.evaluate_random_starts --checkpoint outputs/limit/banked/multi-95-mirror/checkpoints/distilled --geometry outputs/other_tracks/tum/Sochi.npz --spa-plan outputs/other_tracks/tum/plans/Sochi/tyre-95/plan.npz --sections 512 --laps 64 --seed 424242 --output outputs/limit/banked/evidence/Sochi-mirror.json
```

The current policy, `multi26-grip`, needs 14 invented circuits and two runs of about an hour
and 45 minutes. `--random` invents a circuit from a seed. Seeds 1, 3, 5 to 10, 12 to 16 and 18
are used. The planner rejects 0, 2, 4, 11, 17 and 19. Seeds 9000 to 9015 were the sealed test,
of which it rejects 9000, 9001, 9007 and 9009. Equal seeds give identical circuits. The solver
for hidden grip first builds speed profiles for every circuit, which took 25 to 105 s each.
Reports are in the `evidence` folder of each run, in `evidence/sealed-9000`,
`evidence/adaptive-v2` and `evidence/racing`, together with the scripts that measured hidden
grip and races.

```powershell
$tum = 'outputs/other_tracks/tum'; $new = 'outputs/other_tracks/invented'; $circuits = @()
$car = '--config', 'configs/training/spa_limit.toml', '--vehicle-profile', 'banked', '--drs'
foreach ($n in 'Austin', 'Hockenheim', 'Melbourne', 'Sakhir', 'SaoPaulo', 'Sepang', 'Zandvoort', 'BrandsHatch', 'MoscowRaceway', 'Nuerburgring', 'Sochi') {
    $circuits += '--circuit', "$tum/$n.npz", "$tum/plans/$n/tyre-95/plan.npz"
}
foreach ($n in 1, 3, 5, 6, 7, 8, 9, 10, 12, 13, 14, 15, 16, 18) {
    & $python -m scripts.build_provisional_track --random $n --source "Invented circuit, seed $n" --output "$new/$n.npz"
    & $python -m scripts.limit_driver plan @car --geometry "$new/$n.npz" --output-dir "$new/plans/$n"
    $circuits += '--circuit', "$new/$n.npz", "$new/plans/$n/tyre-95/plan.npz"
}
$learn = $car + '--geometry', 'outputs/spa_simulation/spa_v4.npz', '--spa-plan', 'outputs/limit/banked/plan-kerb60/tyre-95/plan.npz', '--n-envs', '32', '--device', 'cuda', '--start-speed-max', '34', '--mirror', '--network', '512', '512' + $circuits
& $python -m scripts.limit_driver distill @learn --iterations 220 --output-dir outputs/limit/banked/multi26
& $python -m scripts.limit_driver distill @learn --iterations 150 --learning-rate 0.0003 --hidden-grip --start outputs/limit/banked/multi26/checkpoints/distilled --output-dir outputs/limit/banked/multi26-grip
```

A short run of the second command on two circuits gave identical weights twice on the same
computer. Other hardware may differ. The metadata of `multi26-grip` names the fixed controller
as teacher, which was a wrong label. `hidden_grip` in it is right. The adaptive driver changed
after that run, but only in its default doubt and in how it drives a policy. Every circuit now
draws its own starts, so repeating the command of an earlier policy gives a different one.

The first of the two evaluations gives the 2,048 random starts on Spa, the second the laps
and sections of another circuit. `--controller` drives the numerical controller instead
and `--kerb-grip` changes the assumed grip of kerbs. The fits of the surface comparison
use `scripts.fit_cornering --spacing 2 --speed-delay 0.1` with `spa_v3.npz` or
`spa_v4.npz`, the line of `outputs/limit/measured/plan-kerb60` and both vehicle profiles.

Plans made before the planner could slow down on climbs, or before it used a finer speed
grid and a local force reserve, differ from what these commands now produce. Saved plans
and checkpoints still load. The limit controller's brake budget and its lift near the edge
are also newer than the earlier runs, so driving an old plan with it gives slightly
different laps. The measured plan for the calibrated car, one of the older ones, has SHA-256
`00036d9da3e2f99facca996f226c6c3313ccb15b1e4fc8b897c5ac85be3c444d`.

## Numerical references and receipts

Under `outputs/training/experiments/` the plan files are in each run's
`profile/unpaced/` directory, with a plan manifest and expert settings.

| Run | SHA-256 of `plan.npz` |
| --- | --- |
| `m10b-braking` | `2709cfb811c5c2190f2b929c152be6421abbcb7c09df6ad687f4d6fca17319fc` |
| `m13c-acceleration` | `7e35a41623d1a12595657c2629015ac59290c5f116b77867751002641822e16a` |

The M10B racing-line, expert-gate, longitudinal and braking runs supply
the historical controls. M13B depends on the braking run, M13C on M13B,
and M13D on M13C. The [teacher record](../configs/experiments/spa_milestone13d_development_teacher.json)
binds the M13D controller, settings, geometry, two reports and eight receipts.
Dry runs check pins and print commands without executing a scenario.

```powershell
& $python -m scripts.run_experiment configs/experiments/spa_milestone13d_stability.toml --dry-run
& $python -m scripts.run_experiment configs/experiments/spa_milestone13e1_transfer.toml --dry-run
```

To repeat a numerical comparison with its pinned controls present, replace
`--dry-run` with `--output-dir` and a fresh path. Reserve its `-repeat` sibling
as well. Compare plan hashes, outcomes and times within 1 ms. Historical
receipts include absolute paths, exact bytes, source hashes and package
versions. A relocated checkout or different line endings can prevent reuse.
Preserve the evidence and use fresh destinations for new runs.

The M13D record names revision `c9eeb9d`. Neither that revision nor the final
M13 source snapshot contains the exact intermediate evaluator, longitudinal
analysis script and runner from its screen receipt. The verified controller
and results remain available. Exact historical source replay is incomplete.

## Protocol boundaries

M7, M8 and M9 reserved results are historical. The M9 qualification was
consumed. The M10B pace-280 selection is blocked and its selected-independent
recipe also has historical source mismatches. Leave the independent protocol
untouched. No numerical or learned development result authorizes its use.

The first E.1 run ended at the original screen. The current diagnostic recipe
uses that archived evidence and has a different hash from the first invocation.
For the bounded recovery comparison retain `m13-recovery-generalization/development.toml`
and all four evaluation directories. The archived screen arguments with that
scenario file and separate destinations define the comparison. The protocol is
diagnostic only. The rejected corrective fits and PPO continuations require
the historical source snapshot to reproduce training.
