# Classified LiDAR reconstruction of Spa-Francorchamps

## Result

The SPW order supplies dense February–March 2022 point measurements around
the whole circuit. April racing-strip review supports historical
reconstruction at 1,100 stations across five parts of the lap, with
1,081.96 m between adjacent stations sharing lateral support.
White-marking coverage from September 2024 imagery grew from about
859 m to 2,003.93 m. **July 2024 validation coverage
remains 0 m** for the three-dimensional road surface. The two image sets,
LiDAR, telemetry, and FIA event map each describe different observations.

| Task | Result |
| --- | --- |
| 9A · Ingestion | Archive, metadata and coverage inventoried. All 24 delivered files of point measurements decoded. |
| 9B · Deck identification | Five April racing-strip interiors reviewed over 1,124.96 m. All other stations retain unresolved deck identity. |
| 9C · Surface | Historical point-based local fits, spatial holdout diagnostics, cross-sections and sensitivity ranges. |
| 9D · Boundaries and registration | September white-marking reconstruction extended. Original proper rigid transform retained. |
| 9E · Validation | Local comparisons and works screens distinguish historical measurement support from July 2024 applicability. |
| 9F · Export | Station-based historical geometry, explicit gaps, point provenance, figures and a historical-section query contract. |

## Source, inventory and coverage

The Service public de Wallonie supplied order 1797007088490 for
EPSG:3812 bounding box `(762868, 625126, 764414, 627606)`. The 741,181,428-byte
ZIP has SHA-256 `4ae6d64a05091b8c2e704a7c0308a2616bf4f48c5d8204c42c3f73400fbc56fa`.
All 24 LAZ and three delivery-document hashes match the members of the
original archive. Fifteen tiles intersect the previously identified
circuit buffer. The inventory includes header and decoded bounds, point
formats, scales, offsets, flight-time extents, return and source ID
histograms, per-tile checksums and coverage counts. Each LAZ was read in
chunks of at most 500,000 returns. The cache retains 17,952,617 of
159,930,234 returns within 50 m of the 1 m-spaced registered grid. The
tiles are 500 m squares with no decoded returns outside their assigned
half-open footprints.

The decoded easting range is 762,500.00–764,499.99 m, northing is
625,000.00–627,999.99 m, and height is 341.01–565.96 m. The LAS offsets
are zero and decoded return indices are valid. Intensity is available
as an uncalibrated integer with a regional range of 0–5,046. The LAS
format omits RGB and an overlap flag. Across the delivered squares,
861,479 observations repeat a quantized XYZ. No exact duplicate by
XYZ, GPS time, return index and raw source ID was found in the
retained corridor. All 239,995 occupied 5 m cells have returns from
multiple raw source IDs. Observations from the paired instruments and
multiple passes remain in the fit input.
The 1,288 class-10 corridor returns lie 24.29–32.96 m from the nearest
registered sample, near stations 1,040–1,052 m. No class-10 points lie
inside the reviewed racing strips. Classification alone leaves bridge
and elevated-deck identity elsewhere unresolved.

The tiles use LAS 1.2 point format 1 with 0.01 m XYZ quantization. The
projection GeoKeys identify Lambert 2008 (EPSG:3812) and metre units.
The supplied SPW description and tile index identify DNG/Ostend heights
(EPSG:5710). A vertical datum identifier is absent from the LAZ GeoKeys.
The decoded GPS times resolve to 28 February and 3 March 2022. The
provider documentation lists two laser instruments and the source IDs
form nine time-paired 30xxx/40xxx groups. The fits compare collapsed
groups as proxies for passes and compare the two days separately.
Acquisition grouping remains inferred from the data and documentation.

| SPW code | Supplied description | Decoded returns |
| --- | --- | ---: |
| 0 | Debris and unclassified | 59,258,866 |
| 1 | Elevated features including buildings | 998,725 |
| 2 | Ground | 36,439,083 |
| 4 | High vegetation | 63,224,338 |
| 9 | Water | 3,073 |
| 10 | Bridge | 6,149 |
| 15 | High-voltage lines | 0 |

The mean is 26.66 returns/m² over the delivered square footprints. The
5 m cell median is 25.68 returns/m² across classes and 6.16 ground
returns/m². Every station has at least three ground returns within 1 m
of its reference XY. Every 1 m lateral anchor out to ±25 m has at least
three returns of some class. The same ground-class criterion holds at
all anchors for 6,924 stations out to ±10 m, 6,813 out to ±15 m and 5,664
out to ±25 m. This is coverage of the sampled neighborhoods. The road
identity check depends on the dated imagery and layer correspondence.

Attribution for the classified point cloud and its derived samples and
models is Service public de Wallonie, *Nuage de points LIDAR 2021–2022*,
CC BY 4.0 as confirmed in the delivery email. The extracted PDF
describes the survey and classification. The delivered HTML points to
SPW's usage conditions. FormulaRL's crops, screening, fits, and rendering
are derived products. Other geodata retain their existing attributions
and licence terms. [SPW point-cloud catalogue](https://geoportail.wallonie.be/catalogue/ab14b035-c9b0-4c79-a2b6-36811fca96a1.html) · [SPW tile index](https://geoportail.wallonie.be/catalogue/218f0248-a265-4cac-878c-43029d6ada8a.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Earlier source inventory](spa_independent_track_data.md)

## Road-deck selection

The five April orthophoto views provide approximate interior sampling
limits around Eau Rouge, the Raidillon exit, the middle-sector
switchback, the rightward bend in the disputed corridor, and the control
straight. The picks follow the visible racing strip with an inset from
kerbs, paint, runoff and branches. The control straight wraps across
the frozen station seam. The inspected pavement covers 884.97 station
metres beyond the union of the earlier ±5 m raster windows. The five
strips total 8,423 m² in the projected plane.

Points are first located in an imagery-derived polygon and projected
against its reviewed reference branch. The code checks for a competing
disjoint route branch, requires a valid interior offset, screens out
withheld and unsuitable classes, and requires agreement within 0.60 m
of the historical ground layer. It flags a local bridge ambiguity if
three or more bridge-labelled returns occupy a station bin and withholds
that bin and its 2 m neighborhood from fitting. The inspected polygons
contain classes 0 and 2 only. The method withholds racing-deck inference
where April imagery is absent or inconclusive, including unreviewed
crossings, pit roads, runoff transitions, and shadowed areas.

The reviewed polygons contain 189,863 returns. All 62,904 ground-class
returns pass the screens. Class 0 supplies 126,786 screened alternate
observations for sensitivity only. Roughly 80.8% of ground candidates
are also inside PICC road surfaces. PICC was used as a correspondence
check because the public road-surface features lack a reliable racing
survey epoch and can incorporate nearby road areas.

April imagery postdates the LiDAR and the circuit's 16 March reopening.
Continuous April pavement and coherent flight-date ground observations
support historical deck identity in the selected interiors. In the
winter works areas, these observations leave the exact finish and
construction phase at overflight unresolved. The on-track resurfacing
announced for June 2024 further limits transfer. [Circuit operator's March 2022 account](https://www.spa-francorchamps.be/en/news/258_2022-a-season-turned-to-the-future-both-on-and-off-the-track) · [Circuit operator's June 2024 works notice](https://www.spa-francorchamps.be/en/news/445_the-circuit-de-spa-francorchamps-begins-resurfacing-almost-half-of-its-track-in-three-sections)

## Historical surface and uncertainty

The station grid is inherited from the frozen telemetry trajectory.
Each local model uses horizontal forward and left coordinates in metres
and SPW DNG height. The fit position is inside the reviewed strip and
can have a substantial offset from the projected telemetry position.
Elevation at the reference itself is emitted only where its zero
lateral offset has local measurement support. Comparisons at a fitted
position use that position's coordinates.

The fit reports local grade and left-positive crossfall as percent rise
per horizontal metre, bank as a rotation about the pitched forward
tangent, and a unit normal in easting, northing, up coordinates. Bank
is `atan2(crossfall, hypot(1, grade))` using slopes as ratios. A plane
supports a local tangent estimate. A quadratic must improve both
longitudinal and lateral blocked predictions, with a minimum aggregate
improvement, before it supplies profile curvature.

| Historical fit measure | Result |
| --- | ---: |
| Supported station count and fraction | 1,100 / 6,958 (15.81%) |
| Grid-weighted station support | 1,099.96 m |
| Adjacent intervals with common lateral support | 1,081.96 m |
| Support at the projected telemetry position | 730 stations (729.97 grid-weighted m) |
| Reviewed stations with insufficient fit support | 25 |
| Model count | 1,059 planes and 41 quadratics |
| Median point density within fit aperture | 7.35 ground returns/m² |
| Blocked prediction RMSE across patches | 2.34 cm median, 3.93 cm 95th percentile |
| Grade at fit position | −2.07% median, −7.47% to +12.27% |
| Left-positive crossfall | −2.68% median, −5.49% to +5.84% |
| Bank about pitched forward tangent | −1.53° median, −3.13° to +3.34° |
| Crossfall scenario spread | 0.483 percentage points median, 1.198 at the 95th percentile |
| Crossfall sign stable under the stated tests | 1,068 stations |
| Fits sensitive to tested registration shifts | 15 stations |

Supported stations by strip are 148 at Eau Rouge, 238 at the Raidillon
exit, 299 in the middle sector, 214 in the disputed corridor, and 201 on
the start and control straight. The fits use a 5 m longitudinal
half-aperture and up to 4.5 m of lateral half-width. They use medians of
occupied 0.75 m cells and Huber weighting. The 41 quadratic fits give
median longitudinal and lateral profile curvatures of +0.00230 and
−0.00183 m⁻¹, respectively, in their local horizontal coordinates.
Profile curvature remains blank at the plane stations.

The sensitivity table records changes in longitudinal and lateral
aperture, fit centre, cell size, spatial weighting, outlier treatment,
class and return filtering, model choice, and acquisition subsets.
Scenario ranges are empirical sensitivity measures. Spatial holdout
residuals measure local predictive agreement. The LAS quantization, the
nominal SPW campaign accuracy, shared strip adjustments, the
provisional map registration, and the unknown telemetry vertical
datum each limit interpretation of small residuals.
The supplied PDF gives campaign RMSE limits of 1 m horizontally and
0.4 m vertically. The separate catalogue nominal Z statistic is 0.12 m.
Neither establishes local fit accuracy.

There are 1,098 stations with at least two separately fitted candidate
pass groups and 1,093 with fits on both dates. For pass groups, the
median and 95th percentile of same-location height ranges are 3.22 and
6.94 cm, with corresponding crossfall ranges of 0.333 and 0.907
percentage points. Across the two dates these are 1.33 and 3.25 cm,
and 0.136 and 0.607 percentage points. The acquisition subsets share
provider adjustments and therefore constrain repeatability within the
campaign. Shift scenarios use ±1 m lateral and ±1.5 m longitudinal.
Interpolation in a decimation diagnostic from 5 m endpoints differs
from the 1 m local fits by 2.7 mm in height and 0.082 percentage points
in crossfall by RMSE where intervening support is present. The patches
overlap and their errors are spatially correlated.

Including screened class 0 changes the fitted height by a median
absolute 3.52 cm and a 95th percentile of 6.76 cm at the same fit
positions. The corresponding crossfall changes are 0.095 and 0.458
percentage points. Raw-point weighting and removing Huber weighting
change crossfall by 0.144 and 0.064 percentage points at the 95th
percentile. The baseline uses class-2 returns and spatial cells.

## Boundaries and registration

The September imagery review extends the original 13 fragments with
13 more. The pair export covers 2,004 stations and 2,003.93 m
(28.80% of the lap), an addition of 1,144.96 m. The combined median
white-marking width is 10.25 m. Of 188 added manual edge anchors,
150 are within 1 m of a PICC VOB road edge, with a median separation
of 0.288 m across the anchors. Paint and PICC road edges may mark
different features. Existing September widths, including the former
9.84 m median, remain available in the original export.

The proper rigid transform remains scale 1, rotation −1.12513°
counterclockwise and translation `[763484.8542573, 626924.4166070]` m.
Its OSM residual is 2.46 m RMSE and withheld-block residual is 2.58 m.
Current-OSM and archived July-OSM rigid references intersect all
1,145 newly measured September sections within their paired limits.
The similarity hypothesis also lies inside all 1,134 new sections
with matched intersections. These corridor checks leave the absolute
vehicle-to-map registration unresolved. No telemetry transform was
adjusted to fit the painted corridor. [Previous registration and control-line evidence](spa_geospatial_reconstruction.md)

The April asphalt picks and September white markings both place the
disputed 4,970–5,018 m racing corridor to the right of the projected
reference. For example, at 4,984.82 m the historical cross-section
supports offsets from −9.35 to −3.85 m and the local fit is at −6.60 m.
Its height is 368.44 m DNG, its local grade is −2.87% and its crossfall
is +2.75%. Zero lateral offset has no supporting flight-date surface
fit there.

The LiDAR adds a measured transition around the April left edge in
this dispute. Across seven anchors, the median detrended ground height
is −0.009 m for the last metre inside the edge, −0.002 m for the first
metre outside, and +0.028 m for the next metre. Median uncalibrated
intensity increases by 177 and 318 units in those exterior bands over
the inside band when comparing within the same raw source ID and
short station window. All 17 available matched contrasts are positive
for each band. That is local evidence for a pavement/shoulder
transition. The April picks centre the test and the measurements
leave exact edge position, paint and July geometry unresolved.

## Elevation and acceleration comparison

At the 1,100 local fit positions, LiDAR minus historical DTM sampled
at the same XY has median +0.0048 m and RMSE 0.01391 m. At the 730
supported telemetry positions the RMSE is 0.01341 m. LiDAR versus DTM
grade RMSE at common support is 0.0733, 0.0284 and 0.0121 percentage
points for 20, 50 and 100 m secants. The corresponding LiDAR versus
telemetry RMSE is 0.491, 0.513 and 0.284 percentage points. Nine
matched service samples give 0.012 m LiDAR–DTM and 0.074 m
LiDAR–DSM elevation RMSE. The 21 eligible earlier raster surface
patches give a LiDAR–DTM crossfall RMSE of 0.167 percentage points.
These comparisons use overlapping SPW observations and terrain
correspondence screens. PICC road polygons cover 920 fit positions
and 834 corresponding registered telemetry positions.

For the partial LiDAR coverage at reference XY, the first-half
offset to telemetry is +0.838 m over 336 stations. The second-half
RMSE is 0.383 m over 394 stations with that fit, and 0.290 m with the
previous +0.954 m offset. The DTM on this exact restricted support
gives +0.836 m with second-half RMSE of 0.381 m. The earlier full-lap
DTM comparison covers all 6,958 reference stations and gives
0.191 m second-half RMSE. The distribution of supported stations
affects the offset and error statistics. The telemetry vertical datum
remains unspecified. The frozen telemetry length stays 6,957.754758 m,
versus the 7,004 m FIA official centreline, and its held-out
telemetry reconstruction RMSE remains 0.07159 m.
[Earlier elevation and length analysis](spa_geospatial_reconstruction.md)

At the sampled station nearest 1,031.135 m, the LiDAR reference
height is 389.714 m DNG, the DTM is 389.736 m DNG and the telemetry
height is 388.704 m in its local datum. The three 20 m grades are
+0.978%, +1.026% and +1.635% respectively. The historical fit at
lateral offset +0.49 m gives −3.204% crossfall and −1.835° bank.
This adds a three-dimensional surface observation and a grade
comparison to the previously examined transition. July instantaneous
racing-line curvature and the pairing of position and speed remain
unresolved. The frozen 75.285 m/s² (about 7.677 g)
telemetry-derived peak remains as reported.
[Previous acceleration investigation](spa_acceleration_anomaly.md)

## Validity and works

The FIA event notes list changes to paint at Turns 1, 7, 9, 13, 14 and
15 and changes to kerbs or drainage near Turns 2–3 and 9. The
operator reported 2022 works after La Source through Raidillon and
between Brussels and Speaker's Corner. It announced about 3.5 km of
June 2024 resurfacing from T17 through T2, T4 through T8 and T14
through T15, plus pit-lane work. The station brackets in the export
are broad screens derived from the event map and explicitly allow
uncertainty in work limits. Their total flagged distance is larger
than the reported resurfacing distance.
[FIA July 2024 event notes](https://www.fia.com/sites/default/files/decision-document/2024%20Belgian%20Grand%20Prix%20-%20Race%20Director%27s%20Event%20Notes.pdf) · [Circuit works notices](spa_independent_track_data.md)

| Validity flag | Stations | Approximate grid-weighted arc |
| --- | ---: | ---: |
| Historical measurement-supported geometry | 1,100 | 1,099.96 m |
| Historical racing-deck identity unresolved | 5,833 | 5,832.79 m |
| Reviewed historical candidate with insufficient support for a fit | 25 | 25.00 m |
| Sensitive to tested registration shifts | 15 | 15.00 m |
| Candidate for July use under an explicit unchanged-surface assumption | 160 | 159.99 m |
| July 2024 surface unsupported or potentially incompatible | 6,958 | 6,957.75 m |
| July 2024 surface validated | 0 | 0 m |

These are overlapping flags. The conditional July screen requires
a historical fit with stable crossfall sign and registration under
the tested scenarios, a fit position inside paired September
markings by 0.75 m, and a location outside the conservative works
brackets. The 160 candidates are in eight fragments between 3,731
and 3,969 m and are eligible for an assumption review. They have no
event-date vertical verification. The scientific export contains
neither interpolated historical stations nor provisional July values.

## Geometry export and use

All station coordinates use frozen three-dimensional arc distance in
metres. Finite arc arguments wrap at 6,957.754758 m. Lateral offset is
horizontal, measured left of the registered reference, with right-side
offsets negative when the reference lies between the edges. Each export
uses the local observed support limits. The April imagery interior
limits, measured profile support, April physical edge picks at the
dispute and September regulatory paint each have separate fields or
tables. Missing scientific values are blank in CSV and unavailable in
the query.

The historical interface takes `(station_m, lateral_m)` and returns
elevation, an ENU unit normal, and explicit status at exported stations
inside their supported offsets. A simulator can use this contract for
testing with supported historical sections. A continuous driving
surface would additionally need a confirmed horizontal and vertical
registration, policy for gaps and epoch transfer, longitudinal
interpolation with continuity checks, and independently sourced
boundary semantics. The 3D figure connects adjacent supported
cross-sections for visualization only.

```python
from pathlib import Path

from formularl.reference_path import ReferencePath
from formularl.spa_lidar_surface import HistoricalCrossSections

root = Path("outputs")
reference = ReferencePath.load(root / "reconstruction/final/reference_path.json")
surface = HistoricalCrossSections.load(
    root / "independent/spa/lidar/surface/geometry.csv", reference.length_m
)
# The 1 m grid divides the exact lap period into 6,958 stations.
result = surface.query(1031 * reference.length_m / 6958, 0.0)
```

The query snaps within 1 µm of an exported station. A return with
`status="historical_local_surface"` carries elevation in DNG metres,
an ENU normal, source dates and the registration flag at the local
fit position. The result carries `valid_for_july_2024=False`.
Between-station queries, offsets outside support and unsupported
stations carry a reason and no elevation or normal.

## Artifacts and reproduction

Use the nested repository and its virtual environment. The commands
reuse the source cache, registered reference, DTM comparison, and
previous boundary picks. The inventory verifies the existing ZIP and
uses checksummed scan checkpoints. Add `--refresh` to that command to
redecode the LAZ files. Installation from package indexes is only needed
when the environment lacks the optional dependencies.

```powershell
$spaPython = '.\.venv\Scripts\python.exe'
& $spaPython -m pip install -e '.[dev,geo]'
& $spaPython -m scripts.verify_spa_sources
& $spaPython -m scripts.inventory_spa_lidar
& $spaPython -m scripts.extract_spa_lidar_pavement
& $spaPython -m scripts.reconstruct_spa_lidar_surface
& $spaPython -m scripts.reconstruct_spa_boundaries --additional-picks configs/spa_september_boundary_extension.json --output outputs/independent/spa/lidar/september_boundaries
& $spaPython -m scripts.validate_spa_lidar
& $spaPython -m scripts.plot_spa_lidar
& $spaPython -m pytest -q
& $spaPython -m ruff check .
& $spaPython -m ruff format --check .
git diff --check
```

| Artifact under `outputs/independent/spa/lidar` | Contents |
| --- | --- |
| `inventory.json`, `lidar_station_support.csv` | Source and tile hashes, metadata, classification and neighborhood coverage |
| `lidar_coverage.png`, `lidar_cross_track_support.png` | Full-circuit tile and sampled cross-track support diagnostics |
| `pavement_summary.json`, `pavement_stations.csv` | Source checksums, strip limits, physical-edge picks at the dispute, status and per-station counts |
| `reviewed_returns.npz`, `candidates.npz` | Points in reviewed polygons and screened fit input, with tile and raw point-source IDs, GPS time, class, intensity, and terrain correspondence |
| `surface/geometry.csv` | Station geometry, elevations, grades, crossfall, bank, normal, support, counts, residuals, epochs, provenance and validity |
| `surface/profiles.csv`, `surface/sensitivity.csv`, `surface/surface_summary.json` | Supported cross-sections, scenario diagnostics, method and coverage |
| `september_boundaries/` | Combined September white-marking picks, pair offsets, GeoJSON, and coverage summary |
| `validation/` | Elevation, DTM/DSM and PICC comparisons, works and validity masks, disputed-edge and anomaly diagnostics |
| `figures/` | April imagery and candidate classes, historical profiles and cross-sections, boundary and alignment comparisons, and historical 3D overview |

## Verification and performance

The existing environment used Python 3.12.2, laspy 2.7.0, lazrs 0.8.2,
NumPy 2.5.5, SciPy 1.18.1, pandas 2.3.3, Shapely 2.2.0, pyproj 3.8.0,
Rasterio 1.5.2 and Matplotlib 3.11.2. The full inventory took 151.92 s,
including integrity checks and plots, and its verified checkpoint
replay took 16.49 s. Observed peak working set during the cold
inventory was about 545 MiB. The retained per-tile cache uses
197.34 MB compressed. Candidate extraction took 13.86 s, surface
fitting took 45.32 s, the September boundary extension took about
13 s, validation took about 10 s, and the final diagnostic plots
took 10.34 s. The historical query benchmark averaged about 27 µs per supported scalar
query over 11,000 calls after loading the CSV once. The 1,100
exported normals point up and have maximum unit norm deviation
of 3.33 × 10⁻¹⁶.

Local replays reproduced 38 artifacts byte for byte, including the
inventory, screened points, historical geometry, combined and original
September boundaries, comparison outputs and rendered figures. The
final source inventory SHA-256 is
`7a40546b711f74516840583ce3ec606cd201602758c440f128efa648ada358ca`.

The frozen manifest SHA-256 remains
`102964db6864969d8dd88949f1676def4c2727b4d0f80466684952a3d6cd5712`.
All 13 listed freeze and held-out files match their expected
hashes. The five independent source manifests verify 28 other
source files. The full test suite passed 58 tests, and Ruff lint,
Ruff formatting and Git whitespace checks passed. Cache and output
paths remain covered by the repository's existing ignore rules.

## Changed files and commit grouping

1. **Point-cloud ingestion.** `pyproject.toml`, `formularl/spa_lidar.py`,
   `scripts/inventory_spa_lidar.py` and `tests/test_spa_lidar.py`.
2. **Historical deck and surface.** `configs/spa_lidar_pavement_strips.json`,
   `scripts/extract_spa_lidar_pavement.py`, `formularl/spa_lidar_surface.py`,
   `scripts/reconstruct_spa_lidar_surface.py` and
   `tests/test_spa_lidar_surface.py`.
3. **Boundary and comparative validation.**
   `configs/spa_september_boundary_extension.json`,
   `configs/spa_lidar_works.json`, `scripts/reconstruct_spa_boundaries.py`
   and `scripts/validate_spa_lidar.py`.
4. **Diagnostics and handover.** `scripts/plot_spa_lidar.py`, this report
   and [the reconstruction checkpoint](reconstruction_progress.md).

## Simulator decision

Proceed with a vehicle-dynamics implementation against analytic fixtures
and with experimental geometry queries on supported historical Spa
patches. Defer an integrated July 2024 Spa simulation until either
event-date geometry is available or the following modeling decisions
are approved and labeled in the resulting simulator.

- Select a target epoch and approve whether any historical surface can
  stand in for it, including the treatment of the resurfaced sectors.
- Select the registration and vertical reference, with a decision on
  the 4,970–5,018 m corridor and the timing seam.
- Approve how the simulator handles missing decks, bank, and edge
  positions. This applies to any provisional width, interpolation, or
  assumed fallback surface.
- Select regulatory paint, asphalt edge, kerb, or runoff semantics for
  each physical or rules constraint. Approve an uncertainty treatment
  where the chosen feature is unresolved.
- Decide how the reference-trajectory curvature anomaly enters
  simulations and validation, bearing in mind the remaining
  trajectory, timing, lateral position and surface uncertainties.
