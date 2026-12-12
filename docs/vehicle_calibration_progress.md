# Vehicle calibration checkpoint

## Baseline and experimental controls

- Tasks 11A–11G started on 12 December 2026 in the nested FormulaRL checkout at `d21dd51` with a clean worktree. The existing virtual environment passed 71 tests and Ruff lint and formatting for 79 files.
- The 2024 Spa qualifying reconstruction and its holdout are protected inputs. Acquire a separate same-era dry dataset under `outputs/`. Keep the original nominal configuration as the comparison baseline.
- Candidate sessions are 2025 Spa qualifying and sprint qualifying. Review session and lap quality before fixing the driver/session split. Do not compute any final holdout physics scores until fitting, model selection, and evaluation code are frozen.
- Work proceeds in three coordinated streams covering acquisition and native processing, longitudinal inference, and lateral force feasibility. The integrated runner will hash the split manifest, code, frozen reference, and all frozen configurations before final evaluation.

## Acquisition and model selection protocol

- FastF1 loaded the event schedule and results. Its stored session token had expired, and the archive denied timing, weather, car and position downloads. The acquisition uses OpenF1's public historical API as an explicitly recorded alternative. It returns independently timestamped native car and location streams with DRS data. The source change carries lap-timing, status and traffic-quality limitations.
- The calibration estimates a high-speed acceleration envelope from the car speed channel. It screens near-full throttle, stable DRS and gear, supported grade, low estimated lateral demand and complete native derivative windows. The point-mass rollout uses measured segment-entry speed and grade as a separate validation diagnostic.
- Compare nominal, a power-only candidate and a power plus common drag scale candidate. The development score must improve by 5% over nominal. Prefer the one-parameter candidate if it meets that threshold and is within 5% of the best development score. This threshold is an engineering preference, independent of the final scores.
- Mass, brake demand, available tyre grip, downforce, aero balance, load sensitivity and stiffness retain their prior treatment. Evaluate lateral and combined force as conditional feasibility, with native trajectory geometry, per-window support and explicit prior sensitivity.
- All 25 nominal analytical checks passed on a fresh isolated output. The 28 independently acquired Spa source hashes verified. The checkpoint has a pre-work hash snapshot for 58 protected files under the original data, frozen reference, physics results and nominal model.

## Resumed acquisition and first fit

- Restored the existing work and compiled the 40 cached OpenF1 replies offline. The fixed split is six Norris qualifying laps, six Piastri qualifying laps, and two soft-tyre sprint qualifying laps for the final holdout. The byte-for-byte replay covered the manifest and all 28 native stream tables.
- Reviewed FIA technical and sporting rules plus the Spa event map. Both seasons support the same reduced rear-drive and two-state rear-wing architecture. The 2025 mass floor and wing flexibility and slot requirements differ, so fitted values are effective for these dry 2025 observations conditional on the 2024-inspired priors.
- The initial 0.9 s lap rejection threshold excluded all qualifying candidates because of isolated gaps. The final lap screen uses a 1.5 s cap plus an aggregate gap-coverage limit and leaves the 0.6 s derivative and interpolation guard in place. One traffic-affected Piastri lap was excluded before fitting.
- The first integrated fit stopped during a sensitivity case when L-BFGS-B exhausted its line search near a stationary result. The replay uses a uniform limit of 60 line-search steps. The loss, bounds, split and selection thresholds were held fixed. No holdout physics results were opened.

## Pre-holdout freeze

- Development selected `power_shared_drag` with score 0.154029 m/s², versus 0.167059 m/s² for power only and 0.602664 m/s² for nominal. The selected values are 600 kW, 1.340124 m² closed drag area and 1.052955 m² open drag area. The wheel-power value meets the lower bound. Lateral parameters use the prior configuration.
- Exported `configs/formula_vehicle_calibrated_spa.toml` from the exact selected freeze. All original 25 analytical checks passed with the exported profile before holdout scoring. A fresh fitting replay from the byte-identical dataset yielded the same freeze SHA-256 `f7554d1f2fb8ea4fba541a5225cbb57f4c890fa7bab871ca13ea5580072dea65`.
- Model selection and procedure are now sealed. The next command verifies their hashes and opens the two final sprint-qualifying laps for scoring without retuning.

## Completed independent validation

- Verified the frozen procedure and opened the two final sprint-qualifying laps. The selected powered acceleration RMSE was 0.303 m/s², versus 1.377 nominal and 0.349 power-only. Short powered trace RMSE was 1.803 km/h, versus 5.277 and 1.969 km/h. The ten strict scored acceleration rows were all DRS-open. Separate closed-DRS short traces improved, with limited closed-mode evidence.
- Four of nine homogeneous holdout brake windows exceeded the modeled straight braking bound. Optimistic combined-force exceedances were 20/95 steady-corner, 14/20 combined-braking and 44/104 transient-corner samples. All inferred axle loads were positive. These conditional mismatches and the location feed's limited independent geometry support keeping lateral priors.
- Replayed the complete experiment from cached bytes. Identical counts are 29 dataset artifacts, 84 experiment artifacts and eight figures. Holdout provenance SHA-256 is `0027d903723603248f93e64e3eb71560386fe9d7845921be326c6f665f36e0bb`.
- Tasks 11A–11G are complete within the evidence scope. The 85-test suite and Ruff lint and formatting passed. The protected 58 files, the original frozen and held-out hashes and 28 independent sources verified. Bulk artifacts are gitignored. The [scientific report](vehicle_calibration_report.md) records the remaining geometry decisions, reproduction commands and proposed commit separation.
