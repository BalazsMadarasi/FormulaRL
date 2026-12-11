# Spa reported-speed acceleration diagnostic

The frozen export reproduces **75.285192 m/s² (7.67695 g)** for Lewis Hamilton's lap 20, native position sample 63. The three reconstruction laps support a short region of elevated model-derived acceleration. The exact magnitude depends much more on local curvature and along-track correspondence than on car-speed interpolation across the tested clock offsets. The diagnostic combines two telemetry streams with a path model. The resulting number cannot establish the load experienced by the driver or calibrate a vehicle model.

## Native observations and timing

| Quantity | Value |
| --- | ---: |
| Position raw `Date` | 2024-07-27 14:54:58.091 |
| Position `SessionTime` | 4,167.641 s |
| Position time since lap start | 18.137 s |
| Prepared position XYZ in the local telemetry frame | (290.1, 57.0, 388.7) m |
| Provisional correspondence `q` | 1,031.071610 m |
| Continuous XY projection `q` | 1,031.068922 m |
| Fitted 3D arc at projection | 1,031.135399 m |
| Horizontal / signed vertical projection residual | 0.008589 / −0.007141 m |
| Interpolated reported speed | 309 km/h (85.833333 m/s) |

The pipeline uses FastF1's shared `SessionTime`. Raw `Date` values below are displayed as recorded in the prepared file. Car rows 64 and 65 bracket the position timestamp by 6 ms and 435 ms, respectively. Both report 309 km/h, full throttle, no brake and gear 8. The 441 ms bracket is wider than Hamilton's 240 ms lap median. The preceding car interval was 1.120 s, the lap's longest.

| Car sample | Raw `Date` | `SessionTime` (s) | Speed (km/h) |
| ---: | --- | ---: | ---: |
| 62 | 2024-07-27 14:54:56.725 | 4,166.275 | 303 |
| 63 | 2024-07-27 14:54:56.965 | 4,166.515 | 304 |
| 64 | 2024-07-27 14:54:58.085 | 4,167.635 | 309 |
| 65 | 2024-07-27 14:54:58.526 | 4,168.076 | 309 |
| 66 | 2024-07-27 14:54:58.926 | 4,168.476 | 307 |

Hamilton's preceding position interval spans 1.000 s and an 84.167 m 3D chord, flagged as a severe spatial gap. Over that interval, the piecewise-linear car integral is 85.221 m, 1.053 m longer than the position chord. The next interval has a +6.991 m position-minus-car residual, followed by −5.884 m. The existing [telemetry synchronization investigation](../README.md#telemetry-synchronization) treats these short interval differences in the context of neighboring intervals and smoothed windows. Its saved run found Hamilton's least-RMSE shifts at +120 ms on native intervals and +80 ms on 1 s windows, reducing RMSE by 0.112 and 0.188 km/h, respectively. Those small improvements provide weak evidence for any specific common clock correction.

At the fixed projected location, changing the car speed clock by ±120 ms gives 75.037–75.285 m/s² with linear interpolation. Extending the test to ±500 ms gives 74.214–75.285 m/s² across the offsets evaluated. Nearest sampling and either bracketing endpoint give the same result at zero offset. A centered 240 ms piecewise-linear mean gives 75.226 m/s². Earlier offsets cross the 1.120 s car gap, so their small numerical variation is conditional on the interpolation or endpoint assumption. These tests isolate speed pairing. If timing or registration errors move the assigned curvature location, the spatial sensitivity applies independently.

## Curvature and spatial support

The peak is 0.238 provisional metres before a frozen knot. The closest earlier and later projected samples from the pooled training set are Verstappen sample 65 at −10.425 fitted metres and Leclerc sample 71 at +2.302 m. Hamilton contributes one sample within ±20 m, and Leclerc and Verstappen contribute two each. The model's smooth behavior between observations is determined partly by the spline and regularization.

| Driver | Lap | Position sample | Fitted arc from HAM peak (m) | Reported speed (m/s) | Spatial normal estimate (m/s²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LEC | 21 | 70 | −15.751 | 85.903 | 41.375 |
| VER | 17 | 65 | −10.425 | 85.833 | 48.812 |
| HAM | 20 | 63 | 0.000 | 85.833 | 75.285 |
| LEC | 21 | 71 | +2.302 | 86.364 | 73.663 |
| VER | 17 | 66 | +4.188 | 85.833 | 69.865 |
| VER | 17 | 67 | +24.208 | 85.956 | 25.982 |
| HAM | 20 | 64 | +25.916 | 85.833 | 20.182 |
| LEC | 21 | 72 | +28.023 | 86.111 | 16.551 |

Holding peak speed and moving ±2 fitted metres gives 70.101 m/s² upstream and 73.222 downstream. At ±5 m the corresponding values are 62.397 and 68.616 m/s². In the 0.1 m frozen-curve profile at this speed, linear interpolation at the two crossings of 70 m/s² around the peak gives 6.14 m of contiguous support, equivalent to 0.072 s at 85.833 m/s. At 60 m/s² the local interval spans 16.57 m or 0.193 s. These are descriptive readings of the fitted profile. Even the shorter interval contains samples from multiple laps, and each individual lap samples it sparsely. The following bend produces another elevated lobe of opposite signed horizontal curvature.

The frozen comparison curves were built from overlapping position data. Evaluating them at their local closest XY point to the frozen peak and holding speed at 85.833 m/s gives the results below. Using the same provisional `q` produces a similar spread. The model spread measures sensitivity to the curve representation with these data and does not provide a confidence interval. The selected model's small sub-centimetre horizontal residual cannot establish its derivative accuracy.

| Curve | XY separation (m) | Signed horizontal curvature (m⁻¹) | Signed inclination curvature (m⁻¹) | Spatial normal estimate (m/s²) |
| --- | ---: | ---: | ---: | ---: |
| Selected fixed-correspondence spline | 0.000 | 0.0101446 | 0.0012509 | 75.285 |
| Native VER spline | 0.004 | 0.0093480 | 0.0009621 | 69.213 |
| 5 m mean spline | 0.171 | 0.0124218 | 0.0013017 | 92.001 |
| 10 m mean spline | 0.248 | 0.0101182 | 0.0012526 | 75.081 |
| 20 m mean spline | 0.343 | 0.0076011 | 0.0011277 | 56.587 |

On the frozen curve the mean signed heading change per horizontal metre falls from 0.00950 m⁻¹ in a centered 10 m spatial window to 0.00880, 0.00741 and 0.00595 m⁻¹ over 20, 40 and 60 m windows. Over the same windows, mean inclination change per spatial metre grows from 0.00129 to 0.00148 m⁻¹. A wider window averages a different amount of physical turn, so these changes do not identify a preferred smoothing scale.

## Independent route comparison

The geographically blocked OSM registration provides a check on the direction and broader scale of the turn. The rigid fit used here excludes fitted arc 869.719–1,739.439 m, the sector containing the peak. It places the projected peak 1.072 m from the mapped route, inside a single 17.355 m OSM chord. The location of the at-speed peak is therefore finer than OSM's local geometric support. The route was used elsewhere in the registration, and its survey date, map accuracy and lateral relationship to the July 2024 racing trajectory are unknown. [OpenStreetMap relation 284560](https://www.openstreetmap.org/relation/284560)

Both curves are measured along horizontal arc. The heading at each window end uses a 10 m centered chord, with the two chord centers separated by the stated distance. At the nearest OSM projection and with separate ±2 m OSM station perturbations, the comparisons give the following values. They support the sign and approximately 40 m scale of local turning. The 20 m difference remains across the perturbations. A map polyline's straight segment contributes zero within-segment heading change by construction, so it cannot resolve the instantaneous 0.01014 m⁻¹ fitted horizontal curvature or its corresponding acceleration.

| Heading centers (m apart) | OSM vertices in nominal support | OSM nominal turn (°) | OSM ±2 m center range (°) | Frozen turn (°) |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 2 | 5.32 | 5.14–6.47 | 9.95 |
| 40 | 5 | 16.17 | 14.43–16.93 | 16.85 |
| 60 | 7 | 17.57 | 16.88–17.92 | 20.24 |
| 100 | 9 | 14.31 | 13.66–14.97 | 15.73 |

Re-running the blocked fit against the OSM database state on 29 July 2024 gives 5.32°, 16.17° and 17.57° over 20, 40 and 60 m, respectively. The 17.355 m chord is present in both map extracts. This is a check on the effect of later OSM edits, with path measurement dates still unknown.

A separate check uses both visible painted lines in the 1 September 2024 SPW orthophotography. The reconstructed midpoint of the two marks turns +4.84°, +13.61° and +17.60° over heading-center separations of 20, 40 and 60 fitted station metres, versus +9.94°, +16.85° and +20.28° on the frozen trajectory using the same two 10 m chords. The September paint and OSM route support a comparable broad turn and both yield less net 20 m turning than the frozen trajectory. The paint comparison uses the provisional OSM-aligned cross-section locations and manual picks with a working 0.6 m allowance per boundary. At that allowance, opposite errors at the endpoints of a 10 m chord could rotate one heading by about 7°, or two headings' difference by up to about 14° in an unfavorable combination. This geometric sensitivity assumes the full allowance can apply separately at each endpoint. Lateral trajectory differences and the paint date add uncertainty. The September image alone cannot identify the exact July racing trajectory or its instantaneous curvature. [Independent boundary inputs and acquisition](spa_independent_track_data.md)

## Historical elevation around the peak

Eight SPW terrain and surface pixels identified along the provisionally registered path from 980 to 1,100 m provide an altitude and grade comparison. They come from the historical 2021–2022 dataset in the DNG/Ostend vertical datum. The local LiDAR tile dates are 28 February and 3 March 2022. At 1,031 m the terrain and surface products give 389.741 and 389.782 m, respectively, and the frozen Z is 388.705 m in its local datum. DTM minus frozen Z changes from +1.286 to +0.497 m over the 120 m sequence. That variation combines different surface dates, possible position/deck differences and telemetry geometry, even after considering a constant datum offset. [SPW DTM](https://geoportail.wallonie.be/catalogue/a004e570-99d6-4fe5-b83d-49b774409278.html) · [SPW DSM](https://geoportail.wallonie.be/catalogue/5a4c28fe-d30c-493e-861e-a80ebc703b64.html)

| Fitted arc interval (m) | SPW DTM grade (%) | SPW DSM grade (%) | Frozen grade (%) |
| --- | ---: | ---: | ---: |
| 980–1,020 | −2.300 | −2.280 | −1.725 |
| 1,020–1,040 | +0.897 | +0.955 | +1.508 |
| 1,020–1,060 | +2.129 | +2.099 | +3.126 |
| 1,060–1,100 | +10.284 | +10.263 | +10.686 |

Grades use the same frozen horizontal run to normalize each dataset's endpoint elevation difference. The change between 1,000–1,020 m and 1,040–1,060 m secant inclinations, whose centers are 40 m apart, is 0.001214 m⁻¹ in the DTM, 0.001191 m⁻¹ in the DSM and 0.001392 m⁻¹ in the frozen path. The earlier descent and subsequent climb support the broad positive inclination change. Using 1,020–1,031 m and 1,031–1,040 m secants gives 0.000314, 0.000871 and 0.001283 m⁻¹, respectively. Shifting only the shared DTM pixel's elevation by ±0.12 m, using the catalogue vertical accuracy as a perturbation, changes that narrow DTM comparison by about ±0.00242 m⁻¹. This specific perturbation gives a sensitivity rather than a statistical interval. Raster spacing, time of measurement and uncertain road-deck correspondence preclude validating the 9.216 m/s² inclination component at the peak.

## Physical interpretation

Let $s$ be true spatial arc, $s_{xy}$ the horizontal arc, $\psi$ the horizontal heading, and $\theta$ the inclination above horizontal. Differentiating the unit tangent $\mathbf T=(\cos\theta\cos\psi,\cos\theta\sin\psi,\sin\theta)$ with respect to $s$ gives the sum of two orthogonal components.

$$
\frac{d\mathbf T}{ds}
= \cos^2\!\theta\,\frac{d\psi}{ds_{xy}}\,\mathbf e_\psi
+ \frac{d\theta}{ds}\,\mathbf e_\theta .
$$

The repository's horizontal curvature is $\kappa_{xy}=d\psi/ds_{xy}$ and its vertical curvature field is the inclination rate $\kappa_v=d\theta/ds$. The inclination direction $\mathbf e_\theta$ lies in the vertical plane that contains the tangent. The spatial curvature is the norm of the two components and independently equals $|\mathbf r'\times\mathbf r''|/|\mathbf r'|^3$ for derivatives in any regular curve parameter. At the peak, $\theta=0.92972^\circ$ (1.62281% grade), $\kappa_{xy}=0.01014456\ \mathrm{m}^{-1}$, $\kappa_v=0.00125092\ \mathrm{m}^{-1}$, and $\kappa_{3D}=0.01021875\ \mathrm{m}^{-1}$. Multiplying the respective orthogonal curvature components by $v^2$ gives +74.71898 and +9.21598 m/s², with norm 75.28519 m/s². The cross-product calculation agrees to floating-point precision.

This norm describes the positional curve's inertial acceleration perpendicular to travel when traversed at the reported speed. A full acceleration vector also has the tangential term $(dv/dt)\mathbf T$. An accelerometer reads specific force and its frame matters, including the contribution from gravity. The road normal, tyre forces, aerodynamic loading and vehicle motion relative to the reference would require separate evidence. For future simulation, preserve the geometry and timing uncertainty here alongside any independent boundary, road-deck and crossfall validity masks.

## Reproduction

From the nested FormulaRL repository with the prepared telemetry, frozen artifacts and provisional OSM registration in place, run:

```powershell
.\.venv\Scripts\python.exe -m scripts.investigate_acceleration --registration-dir outputs/independent/spa/registration --relief-dir cache/independent/spa
.\.venv\Scripts\python.exe -m scripts.investigate_acceleration --registration-dir outputs/independent/spa/registration_osm_2024 --output outputs/reconstruction/acceleration_anomaly_osm_2024
.\.venv\Scripts\python.exe -m pytest -q tests/test_acceleration_diagnostics.py
```

The script checks the prepared dataset, frozen path, acceleration table and four comparison curves against their input digests. It reproduces all 1,294 rows and writes the peak, native neighborhood, speed and spatial sensitivities, baseline comparison, and sampled profile under `outputs/reconstruction/acceleration_anomaly/`. The optional registration input adds `osm_heading_windows.csv` and records registration and OSM provenance in `summary.json`. The relief input checks the acquired CSV against its source digest and adds historical height, grade and inclination comparisons. Deterministic tests check the tilted-circle curvature components, timestamp interpolation support, and oriented chord headings.
