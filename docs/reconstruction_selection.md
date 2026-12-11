# Frozen selection from reconstruction cross-validation

Select `k12_h128_z2048_balance`. This is a periodic cubic B-spline with
12 m target knot spacing, fixed Task 4 correspondence, equal total weight per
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
