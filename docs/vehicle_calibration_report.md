# Dry Spa vehicle calibration

The selected profile uses 600 kW effective wheel power and drag areas
of 1.3401 m² closed and 1.0530 m² open. On the two sealed sprint
qualifying laps, powered acceleration RMSE fell from 1.377 to
0.303 m/s² and short speed-trace RMSE fell from 5.277 to 1.803 km/h.
The best fit reached the lower power bound. The strict holdout
acceleration windows were all DRS-open. Braking and cornering demands
frequently exceeded the model's conditional force bounds, so this
profile retains the original tyre and downforce priors.

## Scope and evidence

This experiment estimates effective performance for the existing point mass
and dynamic bicycle from qualifying telemetry. The running mass, driveline,
tyre laws, axle loads, analytical road contract and 10 ms RK4 bicycle remain
as specified in the [vehicle parameter provenance](vehicle_parameters.md).
The 2025 minimum mass was 800 kg excluding fuel, with a separate heat-hazard
provision. The profile uses 810 kg as a fixed running-mass assumption and the
telemetry provides no fuel measurement.
[FIA 2025 Technical Regulations, Issue 3, Article 4](https://www.fia.com/sites/default/files/documents/fia_2025_formula_1_technical_regulations_-_issue_03_-_2025-04-07.pdf#page=47)

The baseline is `configs/formula_vehicle.toml`. Spa 2024 qualifying includes
wet observations and contributes no calibration laps.
[FIA 2024 qualifying weather](https://www.fia.com/sites/default/files/2024_14_bel_f1_q0_timing_qualifyingsessionweatherreport_v01.pdf)

The 2025 Belgian Grand Prix remains in the same aero and power-unit era. McLaren
qualifying and sprint qualifying offer two drivers and two session dates at
one circuit. Official timing and classifications anchor the lap context.
The FIA map shows a 7.004 km centreline and two DRS zones. The centreline
length is distinct from telemetry path length and integrated car progress.
[FIA session classifications](https://www.fia.com/events/fia-formula-one-world-championship/season-2025/belgian-grand-prix/session-classifications) ·
[FIA event map](https://www.fia.com/system/files/decision-document/2025_belgian_grand_prix_-_event_notes_-_circuit_map_pit_lane_emergency_exits_quarantine_zone_and_red_zones.pdf)

Both years used a 3.60 m wheelbase limit, rear-wheel drive, a 120 kW MGU-K
limit and a driver-actuated rear flap with an 85 mm maximum deployed gap.
This supports separate effective open and closed aero configurations for
the 2024-inspired model. Wing design and setup still matter.
The 2025 closed slot-gap range tightened from 10–15 mm to 9.4–13 mm, wing
flexibility tests changed, and the fuel-excluded mass floor rose by 2 kg.
Those differences preclude transferring a measured aero coefficient or
tyre estimate between seasons on regulatory grounds alone.
[2024 technical rules](https://api.fia.com/sites/default/files/fia_2024_formula_1_technical_regulations_-_issue_6_-_2024-04-30.pdf) ·
[2025 technical rules](https://www.fia.com/sites/default/files/documents/fia_2025_formula_1_technical_regulations_-_issue_03_-_2025-04-07.pdf#page=30)

In both years the qualifying rules limited activation to marked zones and
allowed Race Control to disable DRS. The one-second proximity condition
applies to the sprint and race. In 2025, the two Spa activation points
were 305 m after Turn 4 and 30 m after Turn 19. The calibration uses
reported wing-state codes and homogeneous time windows. Official zone
locations provide a plausibility check, and activation messages alone
cannot establish a particular car's flap position or aerodynamic load.
OpenF1 documents the DRS code interpretation as provisional. Codes
0 and 1 indicate off, 8 indicates eligibility, and 10, 12 and 14 indicate
open. Ambiguous codes are excluded from mode-specific analysis.
[OpenF1 car-data documentation](https://openf1.org/docs/#car-data)
[2024 Sporting Regulations, Art. 22](https://www.fia.com/sites/default/files/fia_2024_formula_1_sporting_regulations_-_issue_4_-_2024-02-13.pdf#page=22) ·
[2025 Sporting Regulations, Art. 22](https://api.fia.com/system/files/documents/fia_2025_formula_1_sporting_regulations_-_issue_5_-_2025-04-30.pdf#page=23) ·
[2025 Race Director event notes](https://www.fia.com/system/files/decision-document/2025_belgian_grand_prix_-_race_directors_event_notes_v3.pdf)

The FIA qualifying weather reports show dry traces in both sessions.
The Saturday air and track temperature ranges were 22.2–23.7 °C and
35.9–40.1 °C. Friday sprint qualifying ranged 21.8–23.5 °C and 35.9–40.3 °C.
The slick stints and clean timed-lap context corroborate the weather
evidence. [FIA qualifying weather](https://www.fia.com/sites/default/files/2025_13_bel_f1_q0_timing_qualifyingsessionweatherreport_v01.pdf) ·
[FIA sprint qualifying weather](https://www.fia.com/sites/default/files/2025_13_bel_f1_sq0_timing_sprintqualifyingsessionweatherreport_v01.pdf)

Pirelli specified the C4 soft at Spa in both years. The 2025 C1 hard
replaced the 2024 C2 hard. The selected C4 context improves comparability,
while construction, fuel, tyre condition and setup remain sources of
variation. [Pirelli compound nominations](https://press.pirelli.com/both-new-and-familiar-for-spielberg-to-budapest)

The existing FastF1 installation loaded the event schedule and results.
The stored F1 TV token had expired and the official archive rejected the
native data requests. Acquisition switched to OpenF1's documented public
historical API. The adaptation preserves separate car and position sources
and the absolute UTC samples. The native streams may have systematic
timestamp or position errors. Available channels describe driver commands
and reported motion. The Boolean brake channel records activation, and
throttle percentage alone cannot quantify wheel power.
[FastF1 authentication release notes](https://github.com/theOehrly/Fast-F1/releases/tag/v3.9.0) ·
[OpenF1 data access](https://openf1.org/)

## Physical model and identifiability

In supported high-speed, low-lateral-demand windows, the point-mass
full-command prediction is

```text
q = 0.5 rho v^2
a_x = P/(m v) - q CdA/m - Crr (g cos(theta) + q ClA/m) - g sin(theta)
```

Here `v` is reported car speed, `theta` comes from locally supported
telemetry grade, and the drag and downforce areas depend on DRS mode.
The main density assumption is 1.14 kg/m³ in still air. Qualifying station
pressure of 967–968 hPa and air temperatures of 22–23 °C imply approximately
1.14 kg/m³ from the dry ideal-gas law. The 1.11–1.18 kg/m³ cases probe
density sensitivity. The fit checks the power-limited
branch against the production rear-drive and pitch-closure model at the
maximum allowed wheel power. At lower speed the unchanged actuator and
rear-traction limits apply. Paired segment rollouts use the production
point mass, reset to each measured entry speed, hold full throttle and
constant wing mode, and substep along the supported observed grade.
Shifts and unknown deployment can produce a systematic trace gap.

Speed and channel states are observed. Tangential acceleration, grade,
curvature, combined force demand and implied wheel power are estimated.
Power per running mass and density-weighted drag area per running mass
are effective combinations. Changes in mass, deployment, fixed drag and
rolling resistance can trade off over the observed speed interval.
DRS modes differ across track sectors, and wind, tow and deployment can
co-vary. One common drag scale preserves the prior open/closed relation.
The brake pressure, brake split, tyre condition, steering, axle loads,
yaw response, and aero balance cannot be independently recovered here.
The observed braking and cornering demands constrain feasible combinations
from below. Estimating maximum grip, cornering stiffness, or aerodynamic
downforce separately would require additional measurements or stronger
assumptions.

The fit weights observed DRS modes equally, laps equally within a mode,
and contiguous events equally within a lap and mode. With residual
`r = a_model - a_observed`, the pseudo-Huber loss is
`delta^2 (sqrt(1 + (r/delta)^2) - 1)` at `delta = 0.75 m/s²`.
It receives multiplier 1.70 for underprediction and 0.30 otherwise.
Report the square root of twice this weighted loss as the envelope score.
This is a soft upper-envelope objective. Expected command, deployment
and measurement variation prevent interpreting each residual as parameter
error. The acceleration windows are centered, so adjacent accepted rows
share measurements.

Bounded L-BFGS-B starts from the nominal ratios and compares fixed drag
with one common closed/open drag multiplier. It uses 600–760 kW and the
intersection of the documented closed and open drag-area priors. Variants
test flat grade, density, loss asymmetry and a tighter lateral screen.
The objective profile and weighted sensitivity directions quantify local
tradeoffs. Blocked draws preserve related observations and describe
conditional refit spread given this population and objective.

Selection is made on the development envelope score. A candidate must
improve on nominal by at least 5%. Among candidates within 5% of the
best score, prefer the lower-dimensional fit if it also meets the first
threshold. All three profiles and development scores go into the freeze.
The holdout evaluator checks source, reference, input and candidate hashes
before opening the sealed partition.

## Geometry and inverse force bounds

Car-speed derivatives use the irregular native car clock. Position
derivatives use supported local spatial windows on the trajectory reported
by the 2025 feed. OpenF1 describes its location channel as approximate
progress information with limited resolution of where a car is across
the track. [OpenF1 location documentation](https://openf1.org/docs/#location)

The frozen 2024 trajectory locates correspondence and supplies a
windowed comparison. Its geographic registration, the FIA centreline,
the track boundaries and historical LiDAR surface have different
provenance and uses. [Reference path](reference_path.md) ·
[Geospatial reconstruction](spa_geospatial_reconstruction.md) ·
[Historical LiDAR](spa_lidar_reconstruction.md)

The pointwise inverse calculation uses the observed tangential
acceleration, grade, drag and rolling force to estimate longitudinal tyre
demand. At flat bank, the lateral estimate is
`Fy = m v² cos²(theta) kappa_xy`. The implied tangential tyre force
determines quasi-static pitch transfer. Then the existing load-sensitive
tyre law gives the axle peaks. The comparison considers an optimistic
free force split, the prior RWD and brake-force split with free lateral
allocation, and a small-steer zero-yaw-moment sensitivity. Utilization
above one flags conditional infeasibility for that force allocation and
road assumption. The analysis varies tyre grip and downforce, spatial
windows, clock timing and hypothetical constant bank. The historical
bank and the old isolated 7.677 g diagnosis are excluded from parameter
estimation. The lateral tests omit vertical-curvature normal loads,
tyre thermal state and steering reconstruction.

## Dataset and native stream quality

The group assignments were fixed before fitting. Every retained lap is a
2025 Spa McLaren timed lap on the C4 soft. Lap numbers below are OpenF1's
session sequence, and tyre ages are the archive's stint-start age plus
subsequent laps within the stint. Those counts include non-flying laps.

| Partition | Session and date | Driver | Lap, time in seconds, tyre age in laps |
| --- | --- | --- | --- |
| Calibration | Qualifying, 26 July | Lando Norris | 2 (102.076, 4), 5 (101.010, 1), 10 (100.715, 1), 13 (101.078, 4), 16 (100.562, 1), 19 (100.677, 1) |
| Development | Qualifying, 26 July | Oscar Piastri | 2 (101.998, 4), 5 (101.201, 1), 11 (100.626, 1), 14 (101.362, 4), 17 (100.751, 1), 20 (100.647, 1) |
| Final holdout | Sprint qualifying, 25 July | Lando Norris and Oscar Piastri | NOR 11 (101.128, 1), PIA 10 (100.510, 1) |

The elapsed-time screen accepts laps within 1.6% of the driver's fastest
official time in that session and checks sector-time consistency, tyre
stint, flags, deletion and pit context. Out of 64 records, 18 were pit-out
laps, 26 fell outside the fast-lap band, four had another or unverified
compound, one was deleted and one failed the traffic screen. The traffic
screen compared 19 other drivers for each candidate over the lap UTC
interval. It flagged Piastri Q lap 8 for six consecutive samples behind
a car within 45 m in the approximate 12 m lateral corridor. The
disqualification rule required at least three samples. Longer-range
tow and traffic outside the observed corridor remain unresolved.

Retained qualifying laps had 22.3–23.2 °C air and 35.9–40.0 °C track
temperature. The two sprint-qualifying laps had 21.9–22.1 °C air and
36.3–36.7 °C track. Weather observations, slick tyre stints and green or
chequered-finish status all support dry conditions. OpenF1 location rows
have no per-car on-track status. Lap starts are approximate UTC timing
boundaries, and flag interpretation relies on race-control context.

The exports contain 5,392 car rows including boundary padding and
5,431 position rows. There are 5,284 car samples inside the lap bounds.
Median native intervals were 0.240 s for car and 0.240–0.260 s for
position. The largest isolated gaps were 1.36 s and 1.18 s respectively.
There were 46 car and 34 position gaps over 0.60 s. A first 0.90 s
whole-lap gap cap excluded all qualifying candidates. The final screen
accepts complete, corroborated timed laps with isolated gaps up to 1.50 s,
gap intervals summing to at most 8% of the lap, and edge gaps at most
0.55 s. Derivatives, synchronization and speed traces still break at
0.60 s. Car-speed integration is separate from position chord length.
The geometry pipeline flags persistent differences between the two
streams over local recovery windows. Original UTC stamps, native
throttle, brake codes, RPM, gears, speed, DRS and XYZ are in the archive
and derivative tables.

Centered irregular-time quadratic fits use ±0.65 s and ±0.95 s windows.
The median absolute acceleration difference between window choices was
0.219 m/s² on calibration and 0.208 m/s² on development, with 90th
percentiles of 1.56 and 1.81 m/s². Position-based slope uses ±70 and
±110 m windows. The median absolute grade difference was 0.088 and
0.096 percentage points. Neither window spread is a statistical
measurement error model. Step changes and true dynamics can contribute.

The input manifest records 25 driver/session-context replies and 15
lap-scoped field traffic replies, totalling 33.58 MiB. It records the
API version, per-reply URL and SHA-256, native-table SHA-256, and the
source parser versions (FastF1 3.9.2, NumPy 2.5.5 and pandas 2.3.3).
Only the 2025 dataset supplies performance observations.

## Fitted parameters and uncertainty

| Candidate | Effective wheel power (kW) | Closed drag area (m²) | Open drag area (m²) | Calibration score (m/s²) | Development score (m/s²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 700.0 | 1.4000 | 1.1000 | 0.62360 | 0.60266 |
| Power only | 617.952 | 1.4000 | 1.1000 | 0.22497 | 0.16706 |
| **Power and shared drag** | **600.0** | **1.3401** | **1.0530** | **0.21831** | **0.15403** |

The frozen [calibrated profile](../configs/formula_vehicle_calibrated_spa.toml)
uses the two-parameter result. It improved the development score by 74.4%
from nominal and by 7.8% from the power-only candidate. The inferred
shared drag scale is 0.95723. The 600 kW lower bound is active. The
calibrated ceiling approximates available propulsive power in the scored
conditions. A car capable of delivering more power under other deployment
or gearing conditions can produce this result. The 617.952 kW fit is a
viable prior-constrained comparison.

The bounded fits converged in 6 and 10 iterations and 10 and 16 objective
evaluations respectively, with projected-gradient convergence. The code
uses a uniform line-search cap of 60 after a sensitivity refit exhausted
the original search near a stationary result. The scalar vectorized
power-branch predictions agree with the production point mass to
floating-point precision on the fitting windows. The profile explores
11 shared drag scales between 0.7857 and 1.1818. The local weighted
power and shared drag directions have cosine −0.981 and their two-column
condition number is 11.46. Power and unmeasured deployment share the same
local direction. The mass-power cosine is −0.948, while the
rolling-drag cosine is +0.998 over this speed and mode sample. Rolling
resistance has much smaller local magnitude than drag. The sensitivity
matrix has four numerical directions for seven tested combinations,
with the fourth weak. Separate physical values cannot be inferred
from its numerical rank alone.

The seed-1171 whole-lap resampling used 32 draws from six calibration
laps. The conditional 5th–95th percentile range is 609.9–630.9 kW for
power only, and 600.0–634.7 kW and drag scale 0.9347–1.0460 for the shared
fit. Sparse closed-mode events and the active bound limit the usefulness
of those ranges. The shared fit ranged from 600.0 to 645.1 kW and
0.9079 to 1.0602 across the registered one-at-a-time scenarios. Flat grade
produced 645.1 kW and a drag scale of 1.0602. These are conditional
scenario results and resampling spreads. They omit cross-team and
cross-circuit uncertainty and cannot establish confidence coverage for
McLaren hardware.

## Longitudinal support and validation

The strict powered screen requires throttle at least 98%, brake off,
60 m/s or higher, a supported grade, low inferred lateral demand below
0.50 g and a homogeneous DRS and throttle state throughout the derivative
window. The gear guard extends 0.20 s beyond the ±0.65 s derivative
neighborhood. Counts below are sequential, with each row assigned to its
first failed criterion.

| Screen | Calibration | Development | Final holdout |
| --- | ---: | ---: | ---: |
| Native in-lap car rows | 2,269 | 2,262 | 753 |
| Throttle or brake | 712 | 736 | 244 |
| Unsupported acceleration window | 381 | 427 | 141 |
| WOT or DRS changed in window | 292 | 259 | 90 |
| Gear guard | 319 | 297 | 108 |
| Below 60 m/s after earlier filters | 0 | 0 | 0 |
| Unsupported grade | 49 | 29 | 7 |
| High or unsupported lateral demand | 474 | 481 | 153 |
| **Strict powered rows** | **42** | **33** | **10** |
| Closed / open | 2 / 40 | 2 / 31 | 0 / 10 |

The two calibration closed-DRS rows come from two separate events. Each
contributes a quarter of the mode-balanced fit weight. The projected
open-state samples broadly follow the Kemmel sector (roughly
1.61–2.30 km in reference station) and the straight wrapping around the
lap seam (roughly 6.82–6.95 km and 0–0.25 km). This corroborates the
coding and the FIA zone map at the resolution of the feeds.
Qualifying and sprint qualifying still combine changes in location,
mode, wind and deployment. The model's DRS ratio is a prior choice.

| Metric | Partition | Nominal | Power only | Power and shared drag |
| --- | --- | ---: | ---: | ---: |
| Powered acceleration RMSE (m/s²) | Calibration | 1.263 | 0.318 | 0.305 |
| Powered acceleration RMSE (m/s²) | Development | 1.372 | 0.342 | 0.322 |
| Powered acceleration RMSE (m/s²) | Final holdout | 1.377 | 0.349 | 0.303 |
| Speed trace RMSE (km/h) | Calibration, 37 segments | 5.073 | 1.734 | 1.657 |
| Speed trace RMSE (km/h) | Development, 40 segments | 5.287 | 2.354 | 2.222 |
| Speed trace RMSE (km/h) | Final holdout, 11 segments | 5.277 | 1.969 | 1.803 |
| Envelope score (m/s²) | Final holdout | 0.61579 | 0.22549 | 0.19289 |

L-BFGS-B and development selection were frozen before the holdout opened.
The ten strict holdout observations vary from 280 to 334 km/h and from
0.60 to 4.16 m/s² measured tangential acceleration. Selected median
acceleration residual is +0.054 m/s² overall, +0.463 m/s² for Norris
(four rows) and −0.022 m/s² for Piastri (six rows). The broader
segment-entry rollouts include closed DRS and shift transients. Holdout
trace RMSE went from 4.10 to 1.41 km/h for closed mode and 6.26 to
2.13 km/h for open mode. This measures short open-loop intervals with
known entry speed and estimated grade. In the holdout Norris median
segment-end error was −1.38 km/h and Piastri's was +1.77 km/h.
The strict acceleration score therefore has independent open-mode
support, and closed-mode validation is limited to the separate
short-trace evidence.

In the wider near-full-throttle pool below 216 km/h the selected
point-mass model marked 23 calibration, 19 development and five holdout
rows as rear-traction limited. These are model classifications away
from the strict fit, where braking release, lateral force, gearing and
delivered throttle are uncertain. The drive-force ceiling retains its
prior. Development near-full-throttle rows failing the gear guard
had 2.50 m/s² acceleration RMSE, versus 0.32 m/s² on the strict rows.
The model does not resolve torque interruption or electrical deployment.

## Braking and combined-force evidence

Comparing the inferred deceleration in homogeneous brake-on intervals
with the straight point-mass braking limit yields 9 of 36 calibration,
11 of 38 development and 4 of 9 holdout rows beyond that limit for the
selected model. Median observed-minus-limit acceleration margins were
+5.38, +6.60 and +3.61 m/s² respectively. The strict low-lateral
and brake-window screens have no common support. Braking evidence is
therefore primarily from corner entry, where geometry and longitudinal
and lateral force allocation matter. Reported speed derivatives can
also exaggerate short deceleration peaks. These counts do not identify
maximum brake demand or the brake hardware. The nominal configuration
gives the same exceedance counts.

The windowed force check gives the following **optimistic combined
capacity** exceedances under the zero-bank, no-vertical-curvature
assumption. Counts are spatially and temporally correlated.

| Regime | Calibration, nominal → selected | Development, nominal → selected | Holdout, nominal → selected |
| --- | ---: | ---: | ---: |
| Steady corner | 51 → 51 / 266 | 53 → 53 / 268 | 20 → 20 / 95 |
| Combined braking | 48 → 48 / 63 | 61 → 61 / 75 | 14 → 14 / 20 |
| Transient corner | 105 → 103 / 348 | 97 → 97 / 310 | 44 → 44 / 104 |

The predicted combined-force envelope at the measured speed is too
small for multiple recurring corner regions under these geometry and
load assumptions. In the final holdout the prior axle-split condition
raises the transient-corner exceedances from 44 to 48. No eligible
evaluation had invalid inferred contact. Selected holdout minimum
inferred front and rear loads were 3.776 and 4.615 kN.

The frozen path located 2,328 of 2,328 calibration and 2,327 of
2,330 development position samples, with median XY offsets about
0.037 m and 95th percentiles about 0.18 m. The very close cross-year
agreement can reflect shared timing-feed geometry or processing.
It supports repeatable station correspondence with limited independence
for driver placement. The 70–180 m native spatial windows have
calibration/development median lateral spreads of 0.242/0.269 g and
95th percentiles of 1.493/1.394 g. The ±120 ms clock test gives
95th-percentile lateral spreads of 0.485/0.502 g. The final holdout
respectively gives 1.452 g and 0.533 g for those upper-tail diagnostics.
Eligible sets contained 1,105 calibration, 1,095 development and
375 holdout position samples. The guarded ±90 m region around station
1,031 m contributes no force-fitting evidence.

In development, the elasticities of grip and downforce trade off across
speed. The high documented combination (closed/open downforce area
5.5/4.6 m², friction coefficient 2.0) still exceeds optimistic capacity
at about 15% of supported corner samples. A constant hypothetical
±2° bank changes the development exceedance rate only modestly in
this experiment. Window length changes both curvature and coverage,
and some repeated combined-braking mismatches survive across choices.
A supplementary net-heading-change development diagnostic also left
the combined-braking conflict. Under-resolved trajectory, absent
bank and vertical-curvature normal loads, and unknown grip and
aerodynamic loading limit interpretation. The existing lateral
parameters are retained as priors and provide a conservative starting
point on analytical roads.

## Analytical validation and engineering handover

The original 25 analytic and numerical checks passed with both profiles
on isolated runs. The selected model passed grade and bank normal
support, combined-force saturation, energy and work accounting, corner
equilibrium, steering and near-floor stability. The ellipse excess
was 2.22×10⁻¹⁶, drag work error 0.050 J, lateral work defect 0.502 J,
and 10 ms RK4 position error 1.59 µm against the finer fixture.
The theoretical speeds below use the original standard-density analytical
plane. Spa's highest reported speed is not an equilibrium observation.

| Flat analytical fixture | Nominal | Selected |
| --- | ---: | ---: |
| 0–100 km/h, closed (s) | 2.610 | 2.608 |
| 0–200 km/h, closed (s) | 4.771 | 4.847 |
| 0–300 km/h, closed (s) | 9.490 | 11.527 |
| Terminal speed, closed / open (km/h) | 329.48 / 356.50 | 317.15 / 343.12 |
| 200 km/h braking distance (m) | 61.51 | 61.65 |

The experiment advances the longitudinal calibration of the reduced
vehicle. A general full-lap integrator still needs road-surface and
boundary geometry with verified station correspondence, event-date
grade and bank, and a policy for gaps. Missing vehicle mechanisms include
vertical-curvature load, individual-wheel dynamics, slip and steering
controls, wind and slipstream, detailed gear and hybrid management,
tyre thermal state and wear. Data from one team, one event and two
session types give limited generalization to races or other tracks.
Adding another circuit without matched driver controls or aerodynamic
observations would not resolve the primary confounding terms.

For Gymnasium, start with the existing analytical road fixtures and a
short, explicitly defined course. Keep deterministic resets, 10 ms
physics, a slower control interval, and explicit termination for loss
of support and the bicycle's sub-8 m/s domain. Use the straight
subsystem for launch and stopping. Track feasibility and energy
diagnostics and compare policies across the selected, power-only and
nominal profiles before benchmarking CPU rollout and GPU training
separately. A full-lap Spa environment still needs a decision on
approved road geometry, track boundaries, unsupported segments and
vertical-contact physics. Those choices can be evaluated independently
from this telemetry calibration.

### Artifacts and reproduction

- [Prepared dataset manifest](../outputs/calibration/dataset/manifest.json) records the inputs, split, weather, sampling, traffic, accepted laps and exclusions.
- [Freeze](../outputs/calibration/experiment/freeze.json), [optimizer and uncertainty record](../outputs/calibration/experiment/optimization.json), [development results](../outputs/calibration/experiment/development/summary.json), [final results](../outputs/calibration/experiment/holdout/summary.json) and [holdout provenance](../outputs/calibration/experiment/holdout/provenance.json) record the scores and checksums. Per-sample acceleration, braking, traces, geometry and forces are in the sibling CSV tables.
- [Lap regimes](../outputs/calibration/figures/selected_laps_and_regimes.png), [acceleration and DRS](../outputs/calibration/figures/acceleration_by_drs.png), [speed traces](../outputs/calibration/figures/powered_speed_traces.png), [braking](../outputs/calibration/figures/braking_envelope.png), [geometry and force feasibility](../outputs/calibration/figures/geometry_and_combined_force.png), [lateral sensitivity](../outputs/calibration/figures/development_lateral_sensitivity.png), [optimizer and identifiability](../outputs/calibration/figures/identifiability_and_optimization.png), and [residual distributions](../outputs/calibration/figures/development_and_holdout_residuals.png).
- [Nominal analytical checks](../outputs/calibration/analytical_nominal/validation.json) and [selected analytical checks](../outputs/calibration/analytical_selected/validation.json) contain the physical invariant tests and fixture rollouts.

Run from the nested FormulaRL checkout with the existing virtual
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
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

Offline replay matched all 29 dataset artifacts and 84 experiment
artifacts byte for byte, including the 32 blocked solves per candidate,
the frozen configuration, and the complete final holdout output.
All eight diagnostic figures matched on replay.
The freeze SHA-256 was
`f7554d1f2fb8ea4fba541a5225cbb57f4c890fa7bab871ca13ea5580072dea65`.
The holdout provenance SHA-256 was
`0027d903723603248f93e64e3eb71560386fe9d7845921be326c6f665f36e0bb`.

On the Windows CPU environment, offline preparation took about 5.1 s.
Fitting and freezing took 12.4 s elapsed including imports
(11.2 s process CPU, 133 MiB peak process working set). Held-out scoring
took 4.3 s including imports (3.2 s CPU, 128 MiB peak). The selected
analytical suite took 13.3 s (12.6 s CPU, 135 MiB peak). Plotting took
about 5.5 s with less than 160 MiB peak process working set. SciPy and
NumPy numerical thread counts were capped at one. No GPU compute or
additional Python packages were required.

The 85-test suite, Ruff lint, format and Git whitespace checks passed.
All 58 pre-work snapshot entries, the 13 original reconstruction
freeze and held-out result checksums, and the 28 independent Spa source
files verified. Git ignores raw replies, native streams, outputs and
plots. The small profile, code, tests and reports are the handover.

A logical commit split would be acquisition and native derivatives with
their tests, fitting and frozen validation with their tests, then the
calibrated profile, plots runner and reports.
