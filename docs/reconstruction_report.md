# Spa-Francorchamps reference trajectory

The reconstruction uses 1,294 native XYZ observations from the 2024 Belgian
Grand Prix qualifying laps of VER, LEC and HAM. The coordinates retain the
telemetry metre scale. The provisional origin is the first position of the
training reference lap, 65 ms after VER's recorded lap start for the full fit.

## Mathematical method

Let $q$ denote provisional 3D polyline arc in metres, with period $L$.
The periodic cubic basis uses $N$ uniformly spaced knots and wraps the
four active control indices on each span. Actual knot spacing is $L/N$.
The four basis polynomials share position, first derivative and second
derivative at every knot, including the seam. The fitted curve is exported
as equivalent piecewise cubics so that the arc integration, projection and
differential geometry can be shared with the interpolating baselines.

With weights $w_i$ normalized to unit total mass and $f(q)$ in metres,
the objective in square metres is

$$
\sum_i w_i \left[\rho_{xy}(\|x_{i,xy}-f_{xy}(q_i)\|)+
\rho_z(|x_{i,z}-f_z(q_i)|)\right]
+\frac{\lambda_{xy}}{L}\int_0^L \|f''_{xy}(q)\|^2\,dq
+\frac{\lambda_z}{L}\int_0^L |f''_z(q)|^2\,dq .
$$

$\rho(r)=r^2$ for ordinary least squares. For Huber loss with transition
$\delta$ in metres, $\rho(r)=r^2$ up to $\delta$, and
$\rho(r)=2\delta r-\delta^2$ above it. This convention matches the
least-squares scale below the transition. The radial XY loss preserves
rotation invariance in the horizontal plane. The Z loss has its own scale.
Each $\lambda$ has units of m⁴. The penalties integrate with respect to the
provisional parameter. They penalize parameter acceleration, which depends
on both spatial curvature and variation of fitted tangent magnitude in
$q$. Fitted arc $s(q)=\int_0^q\|f'(u)\|du$ is computed afterward.

The second derivative is linear per span, so two-point Gauss–Legendre
quadrature integrates each squared penalty exactly. The weighted basis and
square-root penalty rows form augmented least-squares systems for XY and Z.
Translation centering avoids an unnecessarily large constant component.
The SVD solve checks rank and rejects augmented condition estimates at or
above $10^9$. Small knot spacings increase the number of degrees of freedom.
For evenly weighted, densely sampled data the fourth root of a penalty
gives its characteristic reference-metre scale. Discrete sampling and
finite knot spacing change the effective response.

Huber IRLS majorizes each loss with residual weight
$\delta/\max(r,\delta)$. A reprojection step minimizes weighted
XYZ distance against the current cubic within ±12 reference metres of
each original match. Polynomial distance derivatives supply the stationary
points. The search compares those candidates and corridor bounds, restores
driver order including the seam, and holds the preceding parameter for
ambiguous, boundary or non-improving updates. Ambiguity compares distinct
stationary minima separated by more than 8 reference metres and within
0.25 weighted metres. Parameter and coefficient updates share the IRLS
surrogate. The iteration retains an accepted state if a later projection
or solve fails, or if the objective increases. Convergence requires all
three changes to fall below their tolerances, with defaults of $10^{-4}$
relative objective change, 0.05 reference metres for maximum parameter
change and 0.02 m for maximum sampled geometry change. Weighting stays
fixed within each run so objective values are comparable, and native
coordinates, timestamps and sample identities are preserved.

## Reconstruction cross-validation

Each fold trains on the two remaining reconstruction laps. The first
available lap in the fixed order VER, LEC, HAM supplies the provisional
reference and the native spline baseline. The averaging baselines use
equal-driver means on 5 m, 10 m and 20 m grids, then periodic cubic
interpolation. The donor rule uses a 60 m bracket cap with a documented
shortest-bracket fallback for uncovered grid nodes. No real fold needed the
fallback. Each fold recomputes training correspondence and weights, then
independently anchors the omitted lap against the training reference.

A frozen candidate is scored by continuous XY projection within ±50
reference metres of each supported anchor. The reported Z and 3D residuals
use that same lateral match. Coverage and ambiguity are recorded alongside
the residual distributions. Geometry comparisons include a mesh no coarser
than 0.25 reference metres and at least eight samples per knot span.
Derivative percentiles weight this mesh by approximate fitted arc cells.
Finalist diagnostics also evaluate analytic stationary points for grade,
both curvatures, and tangent magnitudes. Crossing detection compares
sampled nonadjacent chords. Fold diagnostics mark the local seam and
largest training gap. The historical 2,182 m feature has a VER-based
coordinate and is omitted from the LEC-reference fold's regional summaries.

The coarse sweep compared 12, 24 and 40 m knots across horizontal penalties
8–2,048 m⁴ and vertical penalties 128–32,768 m⁴. Refinement changed knot
density, penalties, weights, robust scales and correspondence on the best
coarse positional configuration. Sensitivity runs perturbed the balanced
penalties by factors of two. The experiment runner records pooled and
per-driver residuals, fit status and full accepted iteration histories.
It marks the Pareto frontier in pooled 3D RMSE, worst-fold peak absolute
vertical curvature and worst-fold horizontal curvature total variation.
Selection also considers the magnitude of sharp turn curvature, spatial
support, worst-fold error, conditional stability and method complexity.

### Development results

The 38 configurations completed 114 fold runs. Every configuration scored all
1,294 omitted observations, with zero projection failures or ambiguities.
The best fixed candidates improved both horizontal and vertical generalization
relative to the native spline. The averaging baselines had competitive
vertical errors and substantially larger horizontal errors.

| Candidate | Pooled horizontal RMSE (m) | Pooled absolute Z RMSE (m) | Pooled 3D RMSE (m) | Worst fold 3D RMSE (m) | Worst fold peak vertical curvature (m⁻¹) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native spline | 0.07093 | 0.08403 | 0.10996 | 0.12891 | 0.06054 |
| Averaged 5 m | 0.18917 | 0.06115 | 0.19880 | 0.21715 | 0.04066 |
| Averaged 10 m | 0.18869 | 0.06319 | 0.19898 | 0.21419 | 0.01595 |
| Averaged 20 m | 0.19564 | 0.06692 | 0.20677 | 0.22529 | 0.00513 |
| Best coarse fixed, 12 m and 128/2,048 m⁴ | 0.04685 | 0.06312 | 0.07861 | 0.08668 | 0.00664 |
| Fixed Huber on coarse fit | 0.04685 | 0.06373 | 0.07910 | 0.08458 | 0.00522 |
| Iterative ordinary on coarse fit | 0.04603 | 0.06316 | 0.07815 | 0.08605 | 0.00673 |
| Iterative Huber on coarse fit | 0.04603 | 0.06369 | 0.07858 | 0.08381 | 0.00533 |
| Balanced 8 m fixed | 0.04439 | 0.06371 | 0.07765 | 0.08554 | 0.00339 |
| **Selected balanced 12 m fixed** | **0.04577** | **0.06373** | **0.07846** | **0.08618** | **0.00340** |

Omitting VER, LEC and HAM gave selected 3D RMSEs of 0.08618, 0.07629
and 0.07248 m. Uniform and capped-density weights gave 0.07855 and 0.08030 m
on the coarse anchor, compared with 0.07861 m for equal driver mass. Density
was modestly worse for these folds. Equal driver mass gives the same influence
to each qualifying lap despite small differences in sample counts.

Fixed Huber reduced the worst-fold vertical peak, at a small cost to pooled
3D error. Independent Z Huber gave the same scores as joint XY and Z Huber
at the tested 0.25 m XY and 0.12 m Z transitions. Under the strict tolerances,
each iterative fit exhausted 80 updates, decreased its own objective by about
4–5%, and moved native parameters by at most 0.769 m. Its held-out
cross-validation errors changed little relative to the fixed coarse fit.
With a $10^{-3}$ relative tolerance and 0.10 m parameter / 0.05 m geometry
tolerances, iterative Huber converged in 7–8 steps with 0.07867 m pooled
RMSE. Recomputing capped density after strict reprojection redistributed
0.110–0.124% of total weight across the folds. A feedback loop for density
reweighting was therefore unnecessary for the evaluated configurations.

The chosen fit uses 12 m knots, equal driver weight, fixed correspondence,
ordinary least squares, and penalties of 512 m⁴ horizontally and 8,192 m⁴
vertically. The 8 m balanced fit provides a small positional benefit with
50% more coefficients and higher horizontal variation. The 12 m choice
retains a stronger sharp-turn peak and kept vertical peaks near the 8 m fit.
The preference is provisional because the best candidates are close and
there is no independently surveyed derivative target. [Frozen selection](reconstruction_selection.md)

## Frozen held-out evaluation

The selected full fit, four baselines and their provenance were frozen before
opening the three validation positions. Evaluation matched all 1,326 native
observations on every frozen curve, with zero failures and ambiguities. No
configuration changes followed evaluation.

| Driver | Samples | Horizontal RMSE (m) | Absolute Z RMSE (m) | 3D median (m) | 3D RMSE (m) | 3D p95 (m) | 3D max (m) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| NOR, lap 22 | 436 | 0.03860 | 0.05488 | 0.04618 | 0.06709 | 0.12527 | 0.27225 |
| PIA, lap 18 | 446 | 0.03986 | 0.06510 | 0.05135 | 0.07633 | 0.12480 | 0.57535 |
| RUS, lap 15 | 444 | 0.04099 | 0.05789 | 0.05045 | 0.07093 | 0.12252 | 0.33861 |
| All | 1,326 | 0.03984 | 0.05948 | 0.04879 | 0.07159 | 0.12545 | 0.57535 |

| Frozen model | Horizontal RMSE (m) | Absolute Z RMSE (m) | 3D RMSE (m) | 3D p95 (m) |
| --- | ---: | ---: | ---: | ---: |
| Native VER | 0.05303 | 0.08615 | 0.10117 | 0.15062 |
| Averaged 5 m | 0.17339 | 0.05647 | 0.18235 | 0.34603 |
| Averaged 10 m | 0.17564 | 0.05881 | 0.18522 | 0.36659 |
| Averaged 20 m | 0.18288 | 0.06431 | 0.19385 | 0.37026 |
| Selected | 0.03984 | 0.05948 | 0.07159 | 0.12545 |

The selected held-out 3D RMSE is 0.0395 m across nine seam observations,
0.0507 m across five observations in the 29.829 m pooled training gap at
953.95–983.78 reference metres, and 0.0725 m across seven observations
near 2,182 m. Those are small local samples. PIA has the two largest
residuals, both dominated by Z. At 6,917.65 reference metres the residual
is +0.575 m vertically, outside the ±25 m seam window. At 3,884.08 m it is
+0.484 m on a grade transition, with two other laps about −0.25 m near
3,894 m. The data cannot resolve whether this reflects source measurement
variation or a locally smoothed elevation feature.

## Final path geometry

| Quantity | Result |
| --- | ---: |
| Fitted 3D length | 6,957.754758 m |
| Elevation min / max / range | 365.479 / 467.872 / 102.393 m |
| Grade min / max / absolute p95 | −9.383% / +15.101% / 7.525% |
| Signed horizontal curvature min / max | −0.059579 / +0.062456 m⁻¹ |
| Signed vertical curvature min / max | −0.002567 / +0.002330 m⁻¹ |
| Absolute p95 horizontal / vertical curvature | 0.016352 / 0.000805 m⁻¹ |
| Minimum spatial / horizontal tangent per reference metre | 0.98405 / 0.98284 |
| 1 m table | 6,958 rows at 0.999965 m true-arc increments |

At approximately 6,739.47 reference metres the selected horizontal
curvature peaks in the same sharp turn as the native baseline. The largest
vertical extremum is at 3,885.39 m. The strongest grade is near 1,141 m.
Total cyclic horizontal and vertical curvature variations are 1.1263 and
0.1354 m⁻¹, compared with 1.8355 and 1.7203 m⁻¹ for native VER. Maximum
same-parameter departure from the provisional chord geometry is 0.067 m at
the seam, 0.136 m in the largest gap, and 0.040 m near 2,182 m. The detailed
check found zero near-zero tangent samples, chord direction reversals or
sampled XY crossings. XYZ overshoot of the per-span endpoint boxes was
0.213, 0.121 and 0.016 m, respectively. Such excursions can occur at genuine
coordinate extrema.

Using reported speed $v$ interpolated to the 1,294 reconstruction samples,
horizontal normal acceleration is $(v\cos\theta)^2\kappa_{xy}$
and the inclination component is $v^2\kappa_v$. Their vector norm gives
an indicative spatial normal acceleration. The absolute p95 values are
34.72 and 2.37 m/s². Maximum spatial normal magnitude is 75.29 m/s² near
1,031 m at 85.83 m/s, with horizontal curvature 0.01015 m⁻¹ there.
Other baselines give materially different curvature at that location.
The size of this diagnostic is a specific uncertainty for later simulator
calibration. These calculations combine separately sampled speed and a
curvature estimate, and convey no direct acceleration measurement or hard
model limit.

Order-16 arc quadrature had a total span-wise order-doubling difference of
7.27×10⁻¹³ m. Across 1,024 probe distances, the forward/inverse round trip
differed by at most 1.40×10⁻⁹ m. Seam jumps in position, first derivative
and second derivative were 8.53×10⁻¹⁴ m, 4.66×10⁻¹⁵ m per reference metre
and 7.88×10⁻¹⁶ m per reference metre squared.

Same-session residual agreement measures spatial generalization in the
available telemetry. The telemetry can share systematic position errors.
Independent derivative accuracy, track boundaries and crossfall require
external data. [Independent Spa geometry sources](spa_independent_track_data.md)

## Reproduction and artifacts

Run from the nested repository root using the prepared schema-v2 dataset
under `outputs/datasets/`. The experiment and export stages run locally
from checksummed files. Use a fresh `--output` directory on a second freeze.
All additional output locations can be supplied through `--help`.

```powershell
$env:OPENBLAS_NUM_THREADS = '1'
.\.venv\Scripts\python.exe -m scripts.reconstruction_experiments coarse --workers 3
.\.venv\Scripts\python.exe -m scripts.reconstruction_experiments refine --anchor k12_h128_z2048 --workers 3
.\.venv\Scripts\python.exe -m scripts.reconstruction_experiments sensitivity --anchor k12_h128_z2048_balance --workers 3
.\.venv\Scripts\python.exe -m scripts.export_reconstruction freeze --candidate k12_h128_z2048_balance --rationale-file docs/reconstruction_selection.md
.\.venv\Scripts\python.exe -m scripts.export_reconstruction held-out
.\.venv\Scripts\python.exe -m scripts.plot_reconstruction
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

- `outputs/reconstruction/experiments/` contains the candidate registry,
  pooled and per-fold CSVs, and checkpoints with residuals and fit histories.
- `outputs/reconstruction/final/` contains the versioned continuous
  `reference_path.json`, the simulator-ready `geometry_1m.csv`, and the
  frozen manifest. It also contains the baseline curves and geometry,
  residual, and speed/curvature diagnostics. [Evaluator usage](reference_path.md)
- `held_out_summary.csv` and `held_out_regions.csv` contain the full
  median, RMSE, p95 and maximum for each residual dimension and model.
  `held_out_residuals.csv` retains every validation identity and score.
- `figures/` contains the XY and physically scaled 3D path, a lap-wide
  derivative comparison, local geometry near the seam and two other named
  regions, and cross-validation and held-out comparisons.

An independent refit in a fresh directory reproduced the frozen manifest
and all artifact hashes byte for byte. A separate repeat evaluation
reproduced the held-out provenance and all three residual table hashes.

## Independent review

- The numerical mathematics review matched the cyclic basis and its first
  two derivatives against SciPy B-splines to floating-point precision and
  compared batched projection against scalar minimization with ±6 windings.
  Findings led to explicit cyclic end-to-start ordering, trimming
  negligible high-order projection coefficients and adding translation
  back only to the constant polynomial coefficients.
- The validation review checked training-only fold construction and the
  frozen held-out workflow. It implemented stationary-point diagnostics
  and arc-weighted derivative distributions. The runner now covers
  transitive numerical inputs in its cache fingerprint and serializes
  unavailable regional JSON metrics as null.
- The engineering and geospatial review compared weighted projections
  against 950 dense corridor searches and fitted arc against adaptive
  quadrature. It reproduced a continuity check that rejected legitimate
  nonuniform splines and verified the corrected check on 500 examples.
  The optimizer now retains its preceding solution after a projection
  failure. [Independent Spa geometry sources](spa_independent_track_data.md)
