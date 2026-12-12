# Vehicle parameters and force assumptions

The [TOML profile](../configs/formula_vehicle.toml) describes a generic
Formula-style vehicle with dry nominal grip. It can be loaded with
`VehicleParameters.load("configs/formula_vehicle.toml")` or built from its
matching SI defaults. The profile uses public rules to set architecture
and bound selected quantities. Its estimates and assumptions have no
team-specific calibration.

## Public constraints

The April 2024 FIA technical regulations specify a minimum of 798 kg
without fuel (Articles 2.4 and 4.1), minimum front and rear axle masses
of 0.446 and 0.539 times that regulatory minimum during qualifying
(Article 4.2), and a maximum wheelbase of 3.60 m (Article 3.4.2).
The nominal 810 kg includes a 12 kg fuel allowance with fixed total mass.
The nominal 0.46 front fraction gives 367.08 kg front and 430.92 kg rear
at 798 kg, consistent with the axle minima before rounding. That fraction is
also used with fuel in the simulation. [FIA 2024 Technical Regulations, Issue 6](https://api.fia.com/sites/default/files/fia_2024_formula_1_technical_regulations_-_issue_6_-_2024-04-30.pdf)

The same regulations constrain drive to the rear wheels (Article 9.2.1)
and specify separate front and rear brake circuits (Article 11.1.1).
Article 3.10.10 defines adjustable rear wing bodywork. The simulation
accepts externally supplied wing mode. Article 5.3.3's 120 kW limit
applies to the MGU-K. The 700 kW wheel-power parameter is an engineering
estimate of available aggregate propulsive power at the wheels.
[FIA 2024 Technical Regulations, Issue 6](https://api.fia.com/sites/default/files/fia_2024_formula_1_technical_regulations_-_issue_6_-_2024-04-30.pdf)

## Nominal profile

All numerical inputs must be finite. Suggested sensitivity intervals
are engineering exploration ranges. They do not represent measured
uncertainty or guarantee that every cross-combination is representative.
The constructor also admits deliberately simplified analytical fixtures,
including zero aero coefficients, grip, brake effort and CG height.

| Parameter | Nominal SI value | Meaning and provenance | Constructor domain | Suggested sensitivity interval |
| --- | ---: | --- | --- | --- |
| `mass_kg` | 810 kg | Assumed fuel-inclusive mass based on regulated 798 kg minimum plus 12 kg fuel | \(>0\) | 798–910 kg |
| `wheelbase_m` | 3.60 m | Chosen at the regulated maximum | \(>0\) | 3.40–3.60 m |
| `static_front_fraction` | 0.46 | Assumed level-road front weight share, consistent with public axle minima | \((0,1)\) | 0.446–0.461 at 798 kg |
| `cg_height_m` | 0.30 m | Estimated CG height above the contact plane, sets longitudinal pitch leverage | \(\ge 0\) | 0.24–0.36 m |
| `yaw_inertia_kg_m2` | 1,000 kg·m² | Estimated yaw inertia, implies 1.11 m radius of gyration at 810 kg | \(>0\) | 750–1,250 kg·m² |
| `max_wheel_power_w` | 700,000 W | Estimated peak wheel power, includes effective drivetrain losses | \(\ge 0\) | 600–760 kW |
| `max_drive_force_n` | 13,000 N | Assumed low-speed rear-axle actuator ceiling before grip limits | \(\ge 0\) | 10–16 kN |
| `max_brake_force_n` | 30,000 N | Assumed total braking actuator ceiling before grip limits | \(\ge 0\) | 24–36 kN |
| `front_brake_fraction` | 0.58 | Assumed front share of requested braking, set above static front share for forward load transfer under braking | \([0,1]\) | 0.52–0.65 |
| `rolling_resistance_coefficient` | 0.015 | Assumed speed-independent resistance per unit total normal load | \([0,1]\) | 0.008–0.025 |
| `max_steering_angle_rad` | 0.35 rad | Assumed symmetric front road-wheel angle limit | \([0,\pi/2)\) | 0.25–0.50 rad |
| `max_steering_rate_rad_s` | 1.5 rad/s | Assumed maximum road-wheel angle rate | \(>0\) | 0.75–3.0 rad/s |

| Parameter | Closed / open | Meaning and provenance | Constructor domain | Suggested sensitivity interval (closed / open) |
| --- | ---: | --- | --- | --- |
| `drag_area_m2` | 1.40 / 1.10 m² | Estimated drag coefficient-area product | \(\ge 0\) | 1.10–1.70 / 0.85–1.30 m² |
| `downforce_area_m2` | 4.50 / 3.80 m² | Estimated positive downforce coefficient-area product | \(\ge 0\) | 3.50–5.50 / 3.00–4.60 m² |
| `front_fraction` | 0.46 / 0.49 | Assumed front share of aero load, shifted forward as the wing opens | \([0,1]\) | 0.40–0.52 / 0.43–0.55 |

| Tyre parameter | Front / rear | Meaning and provenance | Constructor domain | Suggested sensitivity interval (front / rear) |
| --- | ---: | --- | --- | --- |
| `cornering_stiffness_n_per_rad` | 120,000 / 145,000 N/rad | Assumed initial lateral force slope per axle | \(\ge 0\) | 90–150 / 110–180 kN/rad |
| `friction_coefficient` | 1.70 / 1.70 | Assumed dry lateral friction coefficient at reference axle load | \(\ge 0\) | 1.40–2.00 |
| `reference_load_n` | 3,654 / 4,289 N | Chosen from the rounded static flat-road axle loads at 810 kg | \(>0\) | Fixed during one-at-a-time mass sensitivity tests |
| `load_sensitivity` | 0.10 / 0.10 | Assumed exponent of friction decrease with load | \([0,1)\) | 0–0.20 |
| `longitudinal_grip_ratio` | 1.00 / 1.00 | Assumed ratio of pure longitudinal and lateral maximum forces | \(>0\) | 0.85–1.15 |

The nominal static geometry gives front and rear CG distances of 1.944
and 1.656 m. Steering stiffness thresholds \(F_{y,\max}/C_\alpha\)
are 0.0518 rad front and 0.0503 rad rear at the reference loads. These
are the characteristic slip angles of the assumed saturation curve.

| Road input or constant | Default | Meaning and provenance | Constructor domain | Suggested sensitivity interval |
| --- | ---: | --- | --- | --- |
| `grade_rad` | 0 rad | Explicit fixture angle, positive uphill | \((-\pi/2,\pi/2)\) | Fixture-dependent |
| `bank_rad` | 0 rad | Explicit fixture angle, positive left side up | \((-\pi/2,\pi/2)\) | Fixture-dependent |
| `grip` | 1.0 | Assumed scalar multiplier for both friction axes | \(\ge 0\) | 0.7–1.2 for sensitivity around the dry reference |
| `air_density_kg_m3` | 1.225 kg/m³ | Standard sea-level atmosphere, with fixture overrides | \(\ge 0\) | 1.10–1.25 kg/m³ |
| `STANDARD_GRAVITY_M_S2` | 9.80665 m/s² | International conventional acceleration of free fall | Fixed | Fixed |

The atmosphere and gravity values are public reference conventions.
[U.S. Standard Atmosphere, 1976](https://ntrs.nasa.gov/citations/19770009539) ·
[BIPM International Vocabulary of Metrology, definition 2.12](https://jcgm.bipm.org/vim/en/2.12.html)

## Force laws

### Aerodynamics and propulsion

Dynamic pressure is \(q=\rho V^2/2\) in pascals. Multiplying it by the
drag-area product gives drag \(D\) in newtons, directed opposite velocity
in the model's still air. Multiplying by the downforce-area product gives
positive inward normal force \(A\). Its front fraction supplies \(A_f\).
The equivalent drag line of action passes through the CG. At 300 km/h
the nominal closed-wing values are \(D=5.955\) kN and \(A=19.141\) kN.
The open set reduces both magnitudes and shifts aero balance forward.
The two sets are constant coefficient approximations over their operating
range. Aerodynamic pitch, ride-height sensitivity and stall are deferred.
[NASA Glenn, Drag Equation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/) ·
[Milliken and Milliken, Race Car Vehicle Dynamics](https://www.millikenresearch.com/rcvd.html)

The maximum rear-wheel drive request is \(F_{\rm lim}\) up to
\(|u_{\rm rear}|=P_{\rm lim}/F_{\rm lim}\) and
\(P_{\rm lim}/|u_{\rm rear}|\) above it. This makes the force finite
at rest, with zero instantaneous wheel power there. Zero wheel power
disables drive. The nominal request transitions from force to power at
53.85 m/s. Delivered drive can remain tyre-limited past that speed.
The simplified envelope defers gearing, shifts, engine speed,
hybrid energy deployment and regeneration. A braking request is
distributed to the two axles before each axle's grip limit.
Rolling resistance is a separate dissipative road force with
magnitude \(C_{\rm rr}(N_f+N_r)\) when rolling at full resistance.
[Gillespie, Fundamentals of Vehicle Dynamics](https://www.sae.org/images/books/toc_pdfs/R114.pdf)

### Tyre forces

At positive normal load \(N\) per axle the tyre peak magnitudes are

$$
B_y=\mu_{\rm ref}\,G\,N_{\rm ref}
  \left(\frac{N}{N_{\rm ref}}\right)^{1-k},
\qquad B_x=\lambda B_y .
$$

\(G\) is the local road grip multiplier, \(k\) is the load sensitivity
and \(\lambda\) is the longitudinal grip ratio. \(k=0\) gives the
Coulomb proportional-load case. Positive \(k<1\) gives decreasing
effective friction as normal load rises and zero capacity at zero load.
The exponent models direction and magnitude of a plausible effect
without fitting tyre data. The lumped axle model leaves individual-wheel
load sensitivity and left-to-right load transfer unresolved.
[Load-Sensitive Tire–Road Friction Modeling, section 2](https://www.mdpi.com/2076-3417/15/22/12269) ·
[Milliken and Milliken, Race Car Vehicle Dynamics](https://www.millikenresearch.com/rcvd.html)

Positive slip angle means wheel heading minus axle velocity direction.
It requests a positive wheel-frame lateral force. The pure lateral
law \(F_y^{(0)}=B_y\tanh(C_\alpha\alpha/B_y)\) gives the configured
slope at zero slip, approaches the peak monotonically and keeps
constant stiffness before saturation. A simplified brush/Fiala law
also gives the linear slope at small slip and has an explicit
transition to sliding through its contact-patch model. The tanh
approximation uses the same identifiable initial slope and peak
with a smooth transition and minimal parameters. Camber thrust,
pressure, temperature, relaxation length and post-peak force are
deferred. [Kapania, Trajectory Planning and Control for an Autonomous Race Vehicle, section 3.3.2](https://ddl.stanford.edu/sites/g/files/sbiybj25996/files/media/file/2016_thesis_kapania_0.pdf)

For combined operation the axle first clips its signed longitudinal
request to \([-B_x,B_x]\), then clips \(F_y^{(0)}\) to
\(\pm B_y\sqrt{1-(F_x/B_x)^2}\). The longitudinal priority is a
modeling choice. Larger braking demands reduce available lateral
force, and either component can consume all the available grip.
This models saturation of a force request. Wheel rotation,
slip-ratio dynamics and ABS are outside its scope. The diagnostic
utilization is the Euclidean norm of the two force fractions, with
zero reported for an axle with zero available force.
[Park, Optimal Tire Force Allocation for Autonomous Trajectory Tracking](https://ddl.stanford.edu/publications/thesis/optimal-tire-force-allocation-autonomous-trajectory-tracking)

### Pitch closure

Let \(L=l_f+l_r\) be wheelbase, \(m g_n\) the positive normal
component of weight, and \(F_{g,x}\) the total longitudinal ground
force in body coordinates, including rolling resistance. Then

$$
N_f=\frac{l_r}{L} m g_n + A_f - \frac{h}{L} F_{g,x}, \qquad
N_r=m g_n + A - N_f .
$$

This follows from normal force balance and zero road-tangent
pitch acceleration. Front wheel forces are rotated into the body
frame before summing ground forces. Drag and tangential gravity act
through the CG and contribute no pitch moment about it. At rest
with brakes holding on a slope, the brake reaction can still
produce pitch transfer. The fixed road-plane formulation defers
road vertical curvature, pitch transients, and suspension motion.
[Kritayakirana, Autonomous Vehicle Control at the Limits of Handling](https://ddl.stanford.edu/publications/thesis/autonomous-vehicle-control-limits-handling) ·
[Lovato and Massaro, Curved-ribbon-based track modelling](https://link.springer.com/article/10.1007/s11012-021-01387-3)

Tyre limits depend on normal load, so the load-transfer solver finds
a scalar pitch root. Its signed residual is the trial \(N_f\)
minus the front load predicted by the equation above using the
trial's delivered forces. For an unsteered axle it starts at the
load predicted by the unsaturated longitudinal requests. For a
steered axle it starts at the aero-augmented static load.
The solve uses a safeguarded secant iteration and falls back to
bisection on \([0,m g_n+A]\). It reports a valid solution within
\(10^{-5}\) N residual. An outward residual at a support boundary
returns `loss_of_contact` and the zero-load axle produces no force.
`load_transfer_unresolved` identifies a solve that could not meet
the residual tolerance.

## Further model references

- The planar point mass uses tangential and normal force requests,
  gravity and drag, as in the trajectory model of Subosits and Gerdes.
  [From the Racetrack to the Road](https://ddl.stanford.edu/sites/g/files/sbiybj25996/files/media/file/from_the_racetrack_to_the_road_real_time_trajectory_replanning_for_autonomous_driving_0.pdf)
- Kong et al. compare dynamic and kinematic single-track models and
  discuss singular slip expressions at low speed.
  [Kinematic and Dynamic Vehicle Models for Autonomous Driving Control Design](https://www.research-collection.ethz.ch/items/fc80b713-96b1-43f3-b546-3fc0a5eb500b)
- Hairer, Nørsett and Wanner give the fixed-step Runge–Kutta error
  and stability framework.
  [Solving Ordinary Differential Equations I](https://link.springer.com/book/10.1007/978-3-540-78862-1)
