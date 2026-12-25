# Track reconstruction

Three coordinate systems serve different questions. The frozen path measures
distance along the telemetry fit. A rigid registration places that path on a
Belgian map. The simulator advances along a separate, smoothed horizontal
station. Preserve the mapping between them when comparing events.

## Telemetry and correspondence

FastF1 position and car streams arrive at different times. Keep native XYZ
samples, convert to metres, inspect time gaps and compare displacement with
integrated speed over overlapping intervals. A short interval can have a large
speed residual even when neighbouring errors cancel. Preserve the original
timestamps and seam gap when measuring closure.

The first reconstruction lap supplies a periodic reference. Ordered projection
keeps the assigned stations monotone across wraps and discourages jumps to a
nearby branch. The baseline comparisons use the same local coordinate axes.
The fitted curve describes where the observed cars travelled.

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

## Selection before validation

<!-- selection-start -->

Select `k12_h128_z2048_balance`. This is a periodic cubic B-spline with
12 m target knot spacing, fixed ordered correspondence, equal total weight per
driver, ordinary least squares, and horizontal and vertical second-derivative
penalties of 512 m⁴ and 8,192 m⁴. The identifier retains the coarse anchor's
parameters. The values in the manifest define the refit.

The selected configuration is on the three-metric Pareto frontier. It has
0.07846 m pooled 3D RMSE, 0.08618 m worst-fold RMSE, 0.003402 m⁻¹
worst-fold peak vertical curvature, and 1.1692 m⁻¹ worst-fold horizontal
curvature variation. It projected every observation in each fold. The 8 m
balanced fit improved pooled RMSE by 0.00081 m, with nearly equal peak
vertical curvature, more horizontal variation, and roughly 50% more
coefficients per axis. The 12 m configuration also preserved a stronger
peak for the sharpest turn, although the available telemetry cannot verify
its curvature independently.

Halving the selected vertical penalty improved pooled RMSE by 0.00053 m
and raised the worst-fold vertical peak to 0.004869 m⁻¹. Doubling it
lowered that peak to 0.002298 m⁻¹ with 0.00116 m higher RMSE. The middle
choice keeps the contribution of sharp grade transitions less dependent
on the strongest explored smoothing. Halving the horizontal penalty
raised curvature variation by 14%. Doubling it raised pooled RMSE by
0.00212 m. Across the corresponding folds, the selected horizontal
curvature peaks varied from 0.0613 to 0.0629 m⁻¹.

Iterative Huber had a slightly better worst-fold error, with higher pooled
error, larger derivative peaks and no strict convergence within 80
updates. The looser run converged and returned very similar positional
errors. The fixed ordinary fit is the provisional reference because it
offers comparable positional accuracy, simpler estimation and better
derivative diagnostics in these folds. The differences among the best
candidates are small relative to 0.1 m native coordinate increments and
three-driver validation. A nominally precise ranking would overstate the
evidence.

<!-- selection-end -->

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

Order-16 arc quadrature had a total span-wise order-doubling difference of
7.27×10⁻¹³ m. Across 1,024 probe distances, the forward/inverse round trip
differed by at most 1.40×10⁻⁹ m. Seam jumps in position, first derivative
and second derivative were 8.53×10⁻¹⁴ m, 4.66×10⁻¹⁵ m per reference metre
and 7.88×10⁻¹⁶ m per reference metre squared.

Same-session residual agreement measures spatial generalization in the
available telemetry. The telemetry can share systematic position errors.

A later check showed that it does. Across eight drivers in the 2024 and 2025 sessions,
wet and dry, reported positions repeat one path within 2 to 4 cm sideways. No group of
drivers repeats a line that closely, least of all in both wet and dry. Only the position
along the path varies, so the feed must be snapping cars to a stored path. The residuals above show how well the fit reproduces
that path. They say nothing about driven lines or road edges, and only the speed
channel is evidence of how the cars were driven. This check read the positions of
the two withheld 2025 laps, but not their speeds.

Independent derivative accuracy, track boundaries and crossfall require
external data.

## Loading and querying

```python
from pathlib import Path

import numpy as np

from formularl.reference_path import ReferencePath

reference = ReferencePath.load(Path("outputs/reconstruction/final/reference_path.json"))
lap_length_m = reference.length_m

# Query a distance before the origin and a distance on the next lap.
sample = reference.evaluate([-2.0, 0.0, lap_length_m + 20.0])
xyz_m = np.column_stack((sample["x_m"], sample["y_m"], sample["z_m"]))
tangent = np.column_stack(
    (sample["unit_tangent_x"], sample["unit_tangent_y"], sample["unit_tangent_z"])
)
```

Run the example from the repository root or pass the absolute path to the continuous JSON export. The loader checks its schema and checksum, validates continuity of position and the first two derivatives at joins and the seam, and recomputes fitted arc length from the coefficients. Finite queries wrap into `[0, length_m)`. A scalar query returns zero-dimensional arrays. Array queries preserve the input shape. `reference.sample(1.0)` returns an evenly spaced lap with the duplicate endpoint omitted. The spacing is the fitted length divided by the rounded number of requested intervals, with at least one interval.

| Field | Convention |
| --- | --- |
| `arc_3d_m`, `periodic_u` | Wrapped distance along the fitted three-dimensional trajectory and the corresponding fraction of the lap |
| `reference_q_m` | Spline parameter in metres along the provisional reconstruction reference |
| `x_m`, `y_m`, `z_m` | Cartesian telemetry coordinates in metres |
| `unit_tangent_x`, `unit_tangent_y`, `unit_tangent_z` | Unit vector in the direction of increasing distance |
| `heading_rad` | `atan2(dY, dX)`, in radians from +X toward +Y |
| `inclination_deg` | Angle above the horizontal in degrees, positive uphill |
| `gradient_pct` | Rise per horizontal run, times 100 |
| `horizontal_curvature_inv_m` | Change of heading per XY metre, positive for left turns |
| `vertical_curvature_inv_m` | Change of inclination in radians per fitted 3D metre |
| `tangent_magnitude` | Norm of the derivative with respect to the provisional parameter, in fitted metres per reference metre |
| `geometry_valid` | Both the spatial and horizontal tangents exceed the numerical threshold used for geometry evaluation |
| `nearest_observation_reference_m`, `observation_bracket_reference_m` | Nearest cyclic training parameter distance and bracketing gap in reference metres, available in samples when training parameters are supplied |

Heading wraps at ±π. Use circular differences when comparing headings. The sampling support fields describe the positions of the observations in the provisional parameter. Surface and track-limit interpretation requires independent evidence.

## July 2024 configuration

The FIA Race Director's notes for 26–28 July say that white lines define the regulatory track edges. They list moved white lines at Turns 1, 7, 9, 13, 14 and 15, with kerb or drainage work at Turns 2–3 and 9. The June works resurfaced roughly 3.5 km in three sections, covering T17 through T2 across the lap seam, T4–T8 and T14–T15, plus parts of pit lane. An earlier road edge, a kerb, an outer asphalt edge and a race-day white line can represent different positions. [FIA Race Director's notes, sections 16 and 24](https://www.fia.com/sites/default/files/decision-document/2024%20Belgian%20Grand%20Prix%20-%20Race%20Director%27s%20Event%20Notes.pdf) · [Circuit works announcement](https://www.spa-francorchamps.be/en/news/445_the-circuit-de-spa-francorchamps-begins-resurfacing-almost-half-of-its-track-in-three-sections) · [June reopening notice](https://www.spa-francorchamps.be/fr/news/450_les-travaux-de-resurfacage-termines-le-circuit-de-spa-francorchamps-rouvre-ses-portes-ce-samedi-15-j)

## Public sources

| Source | Geometry, resolution and coordinate reference | Access, rights and 2024 applicability |
| --- | --- | --- |
| SPW 2024 orthophotos | Orthorectified RGB mosaic, 0.25 m ground pixel, Belgian Lambert 72 (EPSG:31370). SPW's catalogue gives no absolute planimetric accuracy figure for this mosaic. Paint, asphalt edges, kerbs and landmarks are candidates for visual inspection. Narrow edge paint can be subpixel, and shadows, contrast, mosaic joins and orthorectification can affect location picks. | Partial Wallonia coverage. Flights on 6 April and 10 August–21 September 2024 straddle the June work and July race. Check coverage and exact flight dates in the mesh and acquisition footprints before attaching the image to the event configuration. A Liège GeoTIFF package and a custom-area download are listed. CC BY 4.0 for the data, with attribution and identification of modifications. [Raster catalogue](https://geoportail.wallonie.be/catalogue/a12b5915-e56e-4827-8e4c-1f774934a2b1.html) · [Flight dates](https://geoportail.wallonie.be/home/communaute-geomatique/actualites/a-la-une-main/geoportail-de-la-wallonie---actualites/les-photographies-aeriennes-orthophotos-2024-de-la-wallonie-sont-en-ligne.html) · [Tile metadata](https://geoportail.wallonie.be/catalogue/a10fa3b2-4122-42ae-a6ff-0745a082615f.html) |
| SPW LiDAR point cloud | Classified return points in 500 m LAZ tiles, approximately 6.8 points/m² over the campaign. ETRS89 / Belgian Lambert 2008 (EPSG:3812) and DNG/Ostend height (EPSG:5710). SPW lists nominal 0.12 m Z accuracy for the campaign. Local point density, interpolation and relative accuracy across a track section require separate checks. Inspect point classes and the flight stripes before fitting any cross sections. SPW uses its own classification mapping, including class 2 for ground and class 10 for bridges. | Public CC BY 4.0 with attribution. Use the tile index to identify flight dates and order a custom-area download. The 2021–2022 acquisitions predate the June 2024 work and may predate some 2022 works. Where dates and decks can be verified, the cloud supports historical elevation and crossfall checks. [Point cloud catalogue](https://geoportail.wallonie.be/catalogue/ab14b035-c9b0-4c79-a2b6-36811fca96a1.html) · [Tile index](https://geoportail.wallonie.be/catalogue/218f0248-a265-4cac-878c-43029d6ada8a.html) · [Campaign specifications](https://geoportail.wallonie.be/lidar) |
| SPW LiDAR terrain and surface rasters | The DTM/MNT represents classified ground, and the DSM/MNS can include vegetation, structures and vehicles. Both have 0.5 m GeoTIFF grids and SPW reports approximately 0.5 m planimetric and 0.12 m absolute vertical accuracy. Lambert 2008 (EPSG:3812) and DNG height (EPSG:5710) per the formal CRS metadata. The DSM prose contains an inconsistent EPSG code. Verify the file's CRS tags on acquisition. | Public CC BY 4.0 with attribution. Subset GeoTIFF downloads, WMS and REST services are listed. The 2024 catalogue update describes local product corrections to the 2021–2022 data. Compare DTM and DSM profiles over clear segments and use points to distinguish the correct deck at crossings. [DTM catalogue](https://geoportail.wallonie.be/catalogue/a004e570-99d6-4fe5-b83d-49b774409278.html) · [DSM catalogue](https://geoportail.wallonie.be/catalogue/5a4c28fe-d30c-493e-861e-a80ebc703b64.html) |
| SPW PICC topography | 3D vector cartography at 1:1,000, in EPSG:3812 or EPSG:31370. SPW describes general accuracy under 0.25 m. Road line layer 20 contains edge classes. Road surface layer 24 provides estimated XY/Z accuracy, survey method, modification dates and minimum/maximum width fields. Inspect the individual feature metadata and check the vertical reference of the download before using Z. | Public edition CC BY 4.0 with attribution and modification notice. The enhanced PICC-vTOPO edition is partner-only. REST layers and custom spatial downloads are listed. The public dataset is continuously updated, and the presence, completeness and survey epoch of the circuit edges remain unconfirmed. Compare identified edges with imagery and FIA's white-line definition. [PICC catalogue](https://geoportail.wallonie.be/catalogue/b795de68-726c-4bdf-a62a-a42686aa5b6f.html) · [Road lines](https://geoservices.wallonie.be/arcgis/rest/services/TOPOGRAPHIE/PICC_VDIFF/MapServer/20) · [Road surfaces](https://geoservices.wallonie.be/arcgis/rest/services/TOPOGRAPHIE/PICC_VDIFF/MapServer/24) |
| OpenStreetMap | Spa circuit relation 284560 is publicly listed, at version 23 with 32 members when checked. OSM node coordinates are WGS 84 longitude and latitude. The route can orient the overlay and check circuit topology. Survey accuracy, sampling density and dated white-line or 3D coverage are unspecified. | ODbL 1.0, with attribution and share-alike requirements for publicly used derivative databases. For a July 2024 snapshot use an historical extract and retain member-way and node versions as well as the relation version. Verify topology against the FIA map and keep separately sourced orthophoto-derived geometry traceable to its own provenance. [Spa relation](https://www.openstreetmap.org/relation/284560) · [OSM licence and attribution](https://www.openstreetmap.org/copyright) |
| Copernicus GLO-30 | Global DSM with nominal 30 m spacing, WGS 84 (EPSG:4326), EGM2008 heights (EPSG:3855). Provider specifications are under 4 m absolute vertical and under 6 m absolute horizontal error at the stated 90% levels. Coarse regional terrain context is the useful scale here. | 2011–2015 source acquisitions with local infilling. The global product has a free licence with specific notices for distribution and modifications. The provider documents available downloads and a restricted 30 m view service. [Product specifications and licence notices](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM) · [View service update](https://dataspace.copernicus.eu/news/2026-8-25-copernicus-dem-30m-view-service-update) |
| FIA 2024 race map and event notes | July 2024 event layout, turn numbers, track-limit rules, pit layout and fixed features. The public PDFs supply diagram and topology information, with no numerical CRS or stated survey accuracy. Use to identify corners and distinguish raceway branches. | The PDFs are publicly readable. No open data redistribution licence was identified for their drawings. The FIA circuit dossier standard identifies richer engineering drawings with 3D centreline, edges and cross sections. Spa's corresponding 2024 survey files, CRS and permitted uses would need confirmation from the custodian. [FIA event map](https://www.fia.com/sites/default/files/decision-document/2024%20Belgian%20Grand%20Prix%20-%20Event%20Notes%20-%20Circuit%20Map%2C%20Pit%20Lane%20Drawing%20and%20Red%20Zones%20V2.pdf) · [2024 Appendix O, Supplement 1](https://www.fia.com/sites/default/files/appendix_o_2024_published_11.06.2024_0.pdf#page=30) |

SPW imagery, LiDAR, terrain and PICC data are credited to Service public de
Wallonie under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Processing includes reprojection, resampling, selection of pavement strips,
surface fitting and tracing visible paint. Route geometry comes from
[OpenStreetMap contributors](https://www.openstreetmap.org/copyright) under
ODbL. Preserve attribution and applicable database share-alike terms.
FIA documents provide context and stay local. Keep source metadata with derivatives.
The tracked `configs/spa_september_boundary_*.json` files hold white-line and kerb
positions read from the 2024 orthophoto. They are modified data © Service public de
Wallonie, CC BY 4.0, and the imagery itself is not tracked.

Other circuits use centrelines and widths of the
[TUM racetrack database](https://github.com/TUMFTM/racetrack-database), LGPL-3.0, and for
Silverstone positions from [OpenF1](https://openf1.org),
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/), which excludes
commercial use. Height and crossfall there come from the
[LIDAR Composite DTM 1 m](https://environment.data.gov.uk/dataset/13787b9a-26a4-4775-8523-806d13af58fc),
© Environment Agency copyright and/or database right 2022. All rights reserved. It is under the
[Open Government Licence v3.0](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/)
and was downloaded through [Mapterhorn](https://mapterhorn.com/attribution). Map data are
© OpenStreetMap contributors, ODbL. These files, and the tracks, laps and viewer exports derived
from them, stay in ignored directories. A built viewer in `viewer/dist` contains them, so
publishing it means meeting all of these terms.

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

Attribution for the classified point cloud and its derived samples and
models is Service public de Wallonie, *Nuage de points LIDAR 2021–2022*,
CC BY 4.0 as confirmed in the delivery email. The extracted PDF
describes the survey and classification. The delivered HTML points to
SPW's usage conditions. FormulaRL's crops, screening, fits, and rendering
are derived products. Other geodata retain their existing attributions
and licence terms. [SPW point-cloud catalogue](https://geoportail.wallonie.be/catalogue/ab14b035-c9b0-4c79-a2b6-36811fca96a1.html) · [SPW tile index](https://geoportail.wallonie.be/catalogue/218f0248-a265-4cac-878c-43029d6ada8a.html) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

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

## Geometry, provenance and uncertainty

The simulation uses the frozen telemetry trajectory as its correspondence
backbone. A periodic quintic follows smoothed positions and a local
paint-constrained lateral adjustment. Gauss–Legendre integration supplies the
new horizontal station, and the final quintic and cubic span coefficients
enable inexpensive periodic queries. `reference_station(s)` returns frozen
3D arc metres and `simulation_station(q)` returns horizontal simulation
metres. The independent XY frame uses positive-left horizontal offset.
Position and derivatives are defined across the seam, including both limits
and the supported default and sensitivity surfaces.

The existing proper rigid EPSG:3812 registration uses rotation
−0.01963717420616443 rad, translation (763484.8542572816, 626924.4166069875) m,
and unit scale. Its withheld OSM block residual is 2.579 m RMS, substantial
relative to local CG clearance. The evidence review uses a separate
0.6 m allowance for identifying paint. The frozen
6,957.754758 m 3D trajectory and its 0.07159 m same-session holdout RMSE remain
scientific trajectory results. The provisional reference is 6,956.066 m in
3D and 6,948.564 m in XY. No official-length scaling was applied.

| Simulation limit provenance | Frozen station metres | Lap share |
| --- | ---: | ---: |
| September 2024 paired paint, re-intersected | 2,000.93 | 28.76% |
| Interpolation across short gaps | 705.98 | 10.15% |
| Transitions to nominal width | 1,119.96 | 16.10% |
| 12 m nominal fallback | 3,130.89 | 45.00% |

This table describes `spa_v1.npz`. In `spa_v2.npz`, further picks between 4,340 and
5,410 m raise paired paint to 2,946.90 m (42.4%) and lower the nominal fallback to
2,422.91 m (34.8%). Its horizontal length is 6,947.679 m, and it matches `spa_v1.npz`
before 4,300 m. The disputed interval described below extends to 5,044.8 m in it.

In `spa_v3.npz` every remaining gap was traced on the same photograph. Paired paint
covers 6,861.76 m (98.6%), interpolation 96.00 m, and no nominal width is left. The
PICC road survey, which was not used, lies a median 0.18 m from the traced lines. It
does not confirm La Source, the foot of Kemmel, the end of the grid or the Bus Stop,
where it follows other edges by up to several metres. At La Source the left line
reaches about 24.7 m from the path but the search stops at 20 m, so the road there is
slightly too narrow. Its manifest also lists 40 kerbs read from the photograph, with
widths to about 0.2 m. This file has no kerb heights, so the simulator treats its kerbs
as flat asphalt. The horizontal length is 6,951.372 m.

`spa_v4.npz` replaces height and crossfall along the whole lap and adds kerb profiles,
with unchanged edges. The [surface script](../scripts/measure_spa_surface.py) fits a plane
that may bend along the road to the 2022 LiDAR returns between the white lines, a median
1,772 returns every 2 m. Single returns scatter by 3.1 cm. Fits to the two sets of flight
strips differ in crossfall by 0.07% of slope in the median and 0.22% at the 95th
percentile. The road leans inward at 99% of corner stations. Kerb height is the median
residual beyond the line over the length of a kerb. Exit kerbs are nearly flat and apex
kerbs rise 5 to 14 cm within 0.6 m. The flights are from February and March 2022, before
the 2024 photograph, and some kerbs may have been rebuilt since.

The source paired coverage was 2,003.93 m. Reconstruction on the shifted
cross sections retained 2,000.93 m, with a maximum 0.0126 m numerical
discrepancy against the re-intersected limits. This number measures
interpolation, while the actual placement still inherits the geographic and
epoch uncertainties. The width interpolation covers gaps up to 110 m.
Longer gaps transition to the nominal limit over up to 40 m at each end.
PICC vectors and April 2022 asphalt corroborate selected edges, with possible
shoulder, access road and branch ambiguities. The historical LiDAR review
strips cover selected interior pavement. These sources leave gaps in the
paired paint record. The resulting width range is 9.101–15.214 m and the peak
sampled absolute width gradient is 0.151 m/m. Geometry manifest · Station provenance

The rigid registration puts the frozen trajectory across the September left
line at frozen stations **4,970.825–5,018.823 m**. The April asphalt picks and
PICC edges track that boundary within about a metre. The earlier alignment
audit showed sensitivity to the registration hypothesis. The simulator
changes its provisional path locally and re-intersects the same paint
polylines. In the disputed interval the path shifts 2.43–4.16 m to the
right and preserves the measured asymmetry. The original rigid transform
and the paint stay fixed. The station table flags the absolute registration
and event-date interpretation as unresolved. Because the
stored path is not a driven line, `spa_v3.npz` accepts the paint here. The PICC survey
agrees with it within a median 0.40 m. The default drive retained
about 2.24 m minimum CG clearance in that interval in simulation.

The default keeps all heights in telemetry-local metres. Its elevation range
is 102.377 m and grade spans −9.17% to +15.00%. The historical 0.5 m DTM
comparison used a fitted +0.954 m offset and gave about 0.191 m remaining-half
RMSE. The simulation treats this as comparative evidence and leaves the DNG
height relationship unresolved. The February–March 2022 LiDAR has 1,100
supported stations and 1,081.96 m of adjacent common lateral support
(15.55%). The bank sensitivity uses approximately 266 m of stable interior
crossfall and 494 m of modeled taper, with crossfall from −5.01% to +5.76%.
It applies the historical slope through a modeled linear cross section
where used. Verified July 2024 physical surface coverage remains **0 m**.
The historical-bank test changed the conservative lap by −0.0113 s and the
minimum clearance by +0.0006 m. The sparse, older support and registration
uncertainty favor zero crossfall as the default.

The provisional filters use Gaussian sigma 2 m in XY and 6 m in Z with
periodic support. The smoothing-only XYZ deviation from the frozen samples
is 0.0174 m RMS and 0.1195 m maximum. The full adjustment, including the
path move near paint, gives 0.4034 m RMS and 4.1702 m maximum. Z alone
changes by 0.00661 m RMS and 0.03968 m maximum. The smoothing-only peak
absolute horizontal curvature falls from 0.06212 to 0.05860 m⁻¹ and peak
absolute vertical curvature falls from 0.002521 to 0.002156 m⁻¹.
These differences quantify second-derivative sensitivity alongside the small
positional change. At the 1,031 m anomaly, the provisional horizontal and
vertical curvatures are approximately 0.00974 and 0.00132 m⁻¹. Multiplying
provisional spatial curvature by the squared telemetry-context speed
(85.833 m/s) still gives about 72.4 m/s². The original 75.285 m/s² estimate
came from a reconstructed trajectory and clock, with no direct measurement of
that peak. The simulator uses the actual modeled velocity and road Hessian,
and the controller uses geometric margins. The anomaly supplied no vehicle
calibration target.

The reported-speed lateral acceleration peak of 75.285192 m/s² on HAM lap 20
(sample 63) combines local trajectory curvature and a separate speed stream.
Short spatial support, registration uncertainty, timing and smoothing affect
this estimate. It is not a measured tyre force. The historical point cloud
and 2024 imagery establish no directly validated July 2024 3D surface length.
The [vehicle model](vehicle_dynamics.md) therefore keeps tyre parameters
independent of this peak.
