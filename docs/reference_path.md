# Continuous reference path

`formularl.reference_path.ReferencePath` evaluates the exported telemetry-derived trajectory at distances measured along the fitted curve. Its coordinate frame uses the original telemetry axes in metres, with X and Y horizontal and Z up. The geographic datum and the car's point of measurement in that frame are unspecified.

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

Heading wraps at ±π. Use circular differences when comparing headings. The sampling support fields describe the positions of the observations in the provisional parameter. Surface and track-limit interpretation requires independent evidence. [Independent Spa geometry sources](spa_independent_track_data.md)

## Continuous representation

The JSON payload stores the knot breaks, four coefficients per span for each coordinate, fitted length, arc quadrature diagnostics and metadata. For span `i`, the coefficients are in descending powers. Set `u = q - breaks_q_m[i]` and evaluate each XYZ component as `c[0, i] * u**3 + c[1, i] * u**2 + c[2, i] * u + c[3, i]`. This representation preserves the full piecewise cubic geometry. Querying the spline by fitted arc requires the additional distance map.

The evaluator integrates `||dXYZ/dq||` over each break interval with order-doubled Gauss–Legendre quadrature. It checks convergence using the sum of absolute changes in span lengths and uses a tolerance of 10⁻⁶ m. For each requested fitted distance it finds the corresponding span and inverts the partial length by bisection. The exported `geometry_1m.csv` table is sampled from this same continuous representation.
