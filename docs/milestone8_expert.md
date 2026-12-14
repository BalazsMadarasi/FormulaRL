# Milestone 8 Spa expert configurations

## Planner and evaluation

`SpaController` now accepts immutable acceleration, braking, lateral acceleration and tyre utilization margins. Its defaults preserve the original 180 km/h, 3.8 m/s², 5.5 m/s², 8.5 m/s² and 0.60 settings. All four archived Milestone 7 diagnostic trajectories reproduced exactly in their timing, dynamics, geometry and actions. The new evaluation used `progress-v1`, so reward columns differ from the Milestone 7 controller export. [Controller implementation](../formularl/spa_controller.py) · [Archived baseline](../outputs/training/milestone7/evaluation/controller-development/evaluation.json) · [Baseline reproduction](../outputs/training/milestone8/experts/sections/baseline/evaluation.json)

The reference path and dynamics retain their existing geometry and calibration. The planner samples the surface every 2 m and computes feasible target-speed and acceleration ranges using projected grade and bank, surface normal curvature, aerodynamic drag and downforce, axle load transfer, and load-sensitive combined-force ellipses. It constrains speed in both directions around the circuit so it can accelerate into and brake out of adjacent targets within its margins. The planner uses centerline force demands and approximate steady yaw balance. The feedback controller can deliver higher transient utilization when correcting departures from the plan. Section and full-lap measurements use `FormulaDrivingEnv.reset` and `step` through the same evaluator as the learned policies. [Evaluation driver](../scripts/evaluate_spa_experts.py)

All configurations completed six diagnostic sections with valid projection. The first four starts come from the Milestone 7 development suite and cover La Source, Eau Rouge and Raidillon, Les Combes through Bruxelles, and the final chicane through the seam. Les Combes through Bruxelles includes the previous 2,484 m low-speed and 2,873 m track-limit failures. The chicane section includes the 6,700–6,719 m failure region. The added Eau Rouge approach (585–1,400 m) and Kemmel Straight (1,420–2,150 m) both start at 35 m/s. Times below are interpolated section crossing times.

| Profile | Ceiling km/h | Acceleration, braking, lateral limits in m/s² | Ellipse fraction | Sum of six section times, s | Highest speed, km/h | Min clearance, m | Peak front / rear utilization |
| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |
| `baseline` | 180 | 3.8, 5.5, 8.5 | 0.60 | 122.445 | 180.001 | 2.308 | 0.599 / 0.606 |
| `ceiling-220` | 220 | 3.8, 5.5, 8.5 | 0.60 | 120.628 | 220.000 | 2.308 | 0.598 / 0.609 |
| `ceiling-250` | 250 | 3.8, 5.5, 8.5 | 0.60 | 120.203 | 249.606 | 2.308 | 0.599 / 0.607 |
| `ceiling-280` | 280 | 3.8, 5.5, 8.5 | 0.60 | 120.491 | 255.155 | 2.308 | 0.598 / 0.608 |
| `pace-220` | 220 | 5.5, 8.0, 12.0 | 0.68 | 107.864 | 220.000 | 2.319 | 0.661 / 0.715 |
| `pace-250` | 250 | 7.5, 10.0, 15.0 | 0.75 | 100.984 | 250.000 | 2.330 | 0.743 / 0.847 |
| `pace-280` | 280 | 9.0, 12.0, 18.0 | 0.82 | 97.760 | 280.087 | 2.318 | 0.867 / 0.991 |

| Section | Baseline, s | `pace-220`, s | `pace-250`, s | `pace-280`, s |
| --- | ---: | ---: | ---: | ---: |
| La Source | 19.410 | 18.076 | 17.157 | 16.569 |
| Eau Rouge and Raidillon | 16.828 | 14.572 | 13.160 | 12.265 |
| Les Combes through Bruxelles | 28.759 | 24.580 | 23.099 | 22.193 |
| Chicane and seam | 21.198 | 19.470 | 19.380 | 19.924 |
| Eau Rouge moving approach | 21.026 | 18.174 | 16.497 | 15.867 |
| Kemmel Straight | 15.223 | 12.993 | 11.691 | 10.943 |

Raising the controller ceiling to 250 km/h with the original margins saved 2.242 s across six sections, 2.140 s of it on Kemmel. Raising the ceiling again to 280 km/h added 5.55 km/h to the Kemmel peak but saved a further 0.014 s there. At the same ceiling of 250 km/h, raising the margins saved 19.219 s across the sections. The combined settings exposed substantial pace in the original dynamics. `pace-280` had the fastest overall section score. `pace-250` was 0.544 s faster in the chicane and seam reset.

## Full development selection

| Profile | Laps | Sections | Default lap, s | Median lap, s | Fastest lap, s | Peak speed, km/h | Minimum CG clearance, m | Peak front / rear utilization |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `pace-220` | 10/10 | 4/4 | 171.670064 | 171.603589 | 169.855387 | 220.001 | 1.869 | 0.662 / 0.757 |
| `pace-250` | 10/10 | 4/4 | 158.458115 | 158.406802 | 157.178232 | 250.210 | 1.865 | 0.745 / 0.857 |
| `pace-280` | 10/10 | 4/4 | 153.813109 | 153.890427 | 153.503108 | 280.130 | 1.858 | 0.869 / 1.000 |

`pace-280` was faster on all ten shared laps than `pace-250`, with a paired median gain of 3.855 s and a 3.645–4.645 s range. The 280 profile was selected for data collection. The 250 profile had additional rear tyre margin and a 158.397246 s randomized-station median. A later full development run qualified the 220 profile as a lower-demand candidate. Its randomized-station median was 171.378296 s and its paired median gain over the 200k reference was 27.739 s. [220 development results](../outputs/training/milestone8/experts/full/pace-220/evaluation.json) · [250 development results](../outputs/training/milestone8/experts/full/pace-250/evaluation.json) · [280 development results](../outputs/training/milestone8/experts/full/pace-280/evaluation.json)

`pace-280` had a 154.423486 s median across eight randomized-station starts. All lap times measure one circuit from the scenario's own start. The default origin is the provisional geometry seam. Each of the 154,346 attempted physics substeps on the 280 profile's full laps succeeded and all projections were valid. Minimum front and rear axle loads were 3,236 and 4,048 N. [Fastest expert replay](../outputs/training/milestone8/experts/full/pace-280/seed_3101.csv)

`pace-280` improved all ten paired scenario times against each Milestone 7 reference. Paired median gains were 45.640 s over the original controller, 45.819 s over DAgger 2 and 44.946 s over the fine-tuned 200k policy. The expert averaged 162.218 km/h across laps and the mean of per-lap peak speeds was 279.998 km/h. The mean durations over 180, 200, 220 and 250 km/h were 59.502, 43.942, 30.264 and 13.064 s, respectively. [Controller reference](../outputs/training/milestone7/evaluation/controller-development/evaluation.json) · [DAgger 2 reference](../outputs/training/milestone7/evaluation/dagger-2-best-development/evaluation.json) · [PPO 200k reference](../outputs/training/milestone7/evaluation/dagger-ppo-200k-final/evaluation.json)

## Curvature and force use

The geometry-driven plan drops from 231.9 km/h at 870 m to 154.4 km/h at the 1,031 m curvature anomaly (horizontal curvature 0.00980 m⁻¹, normal curvature 0.00135 m⁻¹). Grade rises to +14.4% by 1,118 m, where the curvature magnitude is 0.01012 m⁻¹ and the target is 152.3 km/h. The default lap reached 154.4 km/h near 1,031 m and 226–229 km/h through 1,532 m on the way to the 280 km/h Kemmel target. At 1,249 m, a local +0.00872 m⁻¹ horizontal curvature and −0.00072 m⁻¹ normal curvature coincide with a +7.0% climb and a target of 161.4 km/h. The negative normal curvature reduces axle support there. At the 6,700–6,732 m chicane, horizontal curvature changes from −0.02986 m⁻¹ to +0.05838 m⁻¹ over 32 m. `pace-280` targets approximately 57–63 km/h at those sampled stations even with its higher per-axle margins. These demands arise from the provisional road shape and the centerline tracking plan. [Geometry provenance](spa_simulation_report.md) · [Default pace-280 trajectory](../outputs/training/milestone8/experts/full/pace-280/seed_1171.csv)

The `pace-280` default lap spent 60.10, 44.80, 31.10 and 13.75 s over 180, 200, 220 and 250 km/h, respectively, assigning each step's duration to its endpoint speed. No front per-control peak reached 0.90. Rear per-control utilization peaks reached at least 0.90 over 0.50 s, at least 0.95 over 0.15 s and at least 0.999 in one 0.05 s interval near 1,249 m. The longest contiguous sequence of intervals with rear peaks at or above 0.90 was 0.20 s. These durations indicate how often a control interval contained a high-use substep. Continuous substep saturation duration would require finer logging. The default lap completed with at least 1.886 m CG boundary clearance and positive axle loads. The simulator evaluates CG clearance rather than a swept vehicle footprint.

The two `pace-280` acquisition sections that failed under stronger high-speed reset perturbations both reproduced independently. At seed 81527 the car spawned at 1,264.26 m, 41.48 m/s, −0.91 m lateral offset and −0.057 rad heading error. Full-throttle rear saturation and increasing yaw preceded the exit at 1,289.98 m after 0.59 s. At the final accepted state its forward speed was 9.93 m/s, total speed was 45.40 m/s and yaw rate was +6.48 rad/s. Seed 81544 spawned at 5,735.06 m, 56.99 m/s, −0.93 m offset and −0.044 rad heading error. It finished at a forward speed of 8.19 m/s while total speed still measured 50.82 m/s and yaw rate was −4.17 rad/s. Both axles reached their combined capacity before an integration stage exceeded the forward-speed domain. Both final controls requested full throttle and zero brake, and both outcomes were `unsupported_low_speed` with projection status `ok`. The reset speed fraction of the centerline plan is insufficient to guarantee recovery from perturbed states. These episodes remain recorded with training and validation masks disabled. [Perturbed-start results and replay names](../outputs/training/milestone8/experts/perturbed-failure-probes/evaluation.json) · [Dataset manifest](../outputs/training/milestone8/demonstrations-pace-280/manifest.json)

## Reproduction

Run from the nested repository with the local virtual environment. Supply a new output directory to keep the archived evidence intact. Every per-profile evaluation JSON includes exact settings, geometry fingerprint, input and source hashes, and pointers to viewer-format track and trajectory CSVs.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& ./.venv/Scripts/python.exe -u -m scripts.evaluate_spa_experts --phase sections --profiles pace-280 pace-250 pace-220 baseline ceiling-220 ceiling-250 ceiling-280 --output-dir outputs/training/milestone8/experts-repeat
& ./.venv/Scripts/python.exe -u -m scripts.evaluate_spa_experts --phase full --profiles pace-280 pace-250 pace-220 --output-dir outputs/training/milestone8/experts-repeat
```
