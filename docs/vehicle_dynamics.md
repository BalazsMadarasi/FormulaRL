# Vehicle dynamics and calibration

The [nominal profile](../configs/formula_vehicle.toml) sets generic dry
Formula-style assumptions. The [Spa profile](../configs/formula_vehicle_calibrated_spa.toml)
changes effective power and drag using dry qualifying observations. Both use
SI units and fixed mass. The point mass provides force bounds and the dynamic
bicycle supplies the closed-loop state.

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

## Coordinates and balances

$X,Y$ are metre coordinates in a fixed orthonormal road plane. Heading $\psi$ rotates its $+X$ axis toward $+Y$. The body $x$ axis points forward, $y$ points left, and positive yaw rate $r$ and steering angle $\delta$ turn left when viewed from above the plane. Body velocities $u,v$ are in m/s. The front and rear axles lie $a=1.944$ m ahead and $b=1.656$ m behind the nominal CG.

For a fixed grade θ (positive uphill) and bank φ (positive left edge up), start from horizontal axes X, Y and Z with Z up. Raise the forward axis through θ then tilt about that tilted forward axis through φ. Gravity projected onto the resulting plane and its inward normal is

$$
(g_X,g_Y,g_n)=(-g\sin\theta,-g\cos\theta\sin\phi,g\cos\theta\cos\phi).
$$

Rotate the two tangential components through $-\psi$ to obtain the body components. Gravity magnitude is $g=9.80665$ m/s². Position and velocity evolve in the fixed road plane of each experiment. [Lovato et al., three-dimensional quasi-steady race vehicle model](https://www.tandfonline.com/doi/full/10.1080/00423114.2021.1878242)

At the front axle the body-frame velocity is $(u,v+ar)$. Rotate it through $-\delta$ to obtain wheel-frame velocity $(u_f,v_f)$. At the rear, wheel-frame velocity is $(u,v-br)$. Slip is wheel heading minus velocity direction, $\alpha_f=\operatorname{atan2}(-v_f,u_f)$ and $\alpha_r=\operatorname{atan2}(-(v-br),u)$. Rotate the front wheel force back through $+\delta$. Wheel lateral force for positive slip acts left in the wheel frame.

With $(F_x,F_y)$ the sum of tyre, gravity, drag and rolling force in body coordinates, and $(F_{fy}^{b},F_{ry})$ the body-lateral axle forces, the Newton–Euler equations are

$$
\dot X=u\cos\psi-v\sin\psi,\quad
\dot Y=u\sin\psi+v\cos\psi,\quad \dot\psi=r
$$

$$
\dot u=F_x/m+rv,\quad \dot v=F_y/m-ru,\quad
\dot r=(aF_{fy}^{b}-bF_{ry})/I_z .
$$

Tangential gravity and drag act through the CG. Rolling resistance is a lumped contact-plane force opposed to CG motion. It contributes to pitch and dissipates energy. The model accounts for it separately from the driven or braked contact force requests inside the tyre ellipse. Downforce acts inward, split by the aero front fraction. At a fixed plane it changes grip and rolling resistance without producing direct tangential work.

At speed $V=\sqrt{u^2+v^2}$, drag and downforce magnitudes are $\rho V^2(C_D A)/2$ and $\rho V^2(C_L A)/2$. The independently specified DRS modes each supply both coefficient-area products and front load fraction. Rear drive requests the lesser of the force ceiling and the wheel power divided by rear forward speed, with its finite zero-speed force limit. Braking takes priority when both pedals are commanded and uses a fixed requested front fraction. Each axle clips longitudinal force to its load-dependent peak, then limits the smoothly saturating lateral force to its remaining ellipse capacity.

If $A_f,A$ are front and total downforce, and $F_{g,x}$ is the longitudinal ground force, the pitch equation is $N_f=(b/L)m g_n+A_f-(h/L)F_{g,x}$, with $N_r=m g_n+A-N_f$. It uses the delivered, rotated tyre forces plus rolling resistance. The bounded scalar solve returns a signed residual in newtons and reports a support limit when an axle unloads. The quasi-static model omits pitch acceleration, suspension deflection and individual-wheel transfer.

The point mass evolves $\dot s=U$ and $m\dot U=F_{x,\mathrm{net}}$ along the prescribed forward axis. It uses the same component forces and pitch closure, including rear-only drive, with zero slip and steering. Its separate banked cornering calculation trims longitudinal force first. For lateral headrooms $B_i\sqrt{1-(F_{xi}/B_{xi})^2}$ with sum $B$, constant-speed curvature lies in

$$
\big[(m g_Y-B)/(mV^2),\ (m g_Y+B)/(mV^2)\big].
$$

This is an instantaneous force bound without yaw equilibrium or a steering solution. A positive left-up bank lowers the left-turn limit and raises the magnitude of the right-turn limit for the same normal force and tyre capacity. The straight point-mass integrator supports flat and grade-only roads. Use the envelope or the bicycle for bank analysis. [Mono-dimensional race-car model](https://www.mdpi.com/2076-3417/10/4/1498)

## Stepping and validity

The stepper holds pedal, DRS and road conditions across the interval. It evaluates classical four-stage RK4 by default and offers forward Euler for comparison. The steering path slews at the configured maximum rate until it reaches its target. The solver evaluates this exact path at the stage times and splits an interval if the target is reached inside it. Each method checks its returned endpoint, including when diagnostics are disabled. [Hairer, Nørsett and Wanner, Solving Ordinary Differential Equations I](https://link.springer.com/book/10.1007/978-3-540-78862-1)

The coupled bicycle requires $u\ge 8$ m/s and forward front-axle flow. Below that limit it supports exact straight motion with zero steering, lateral velocity, yaw rate and lateral gravity. Lateral gravity smaller than $10^{-14}$ m/s² in that symmetry case is treated as roundoff. Stationary steering is allowed when all holding forces and yaw moment balance. Rolling resistance is proportional to the normal load with coefficient 0.015 at speeds of 0.5 m/s and above, tapering linearly to zero at rest. A standstill launch uses the finite force ceiling and traction limit. Brakes at rest request only the slope-holding force permitted by the pedal and axle caps. A hold residual within $10^{-6}$ N is treated as balanced. [Kong et al., Kinematic and Dynamic Vehicle Models](https://www.research-collection.ethz.ch/items/fc80b713-96b1-43f3-b546-3fc0a5eb500b)

When a straight-moving step reaches zero, the solver brackets the crossing in the step and reintegrates over that interval. Moving forces may be evaluated with zero speed in the bracket extension. The returned state uses the event position and speed zero. `stop_time_s` is measured from the beginning of the step. With a valid hold the clock advances the remaining interval at rest. If gravity requires reverse motion, the result gives the last supported boundary and partial elapsed time. The rotating or steered case exits when a required stage falls below the coupled floor. This gives a defined longitudinal stop case and an explicit end of the lateral model's validity.

## Varying-road bicycle dynamics

### Road coordinates and gravity

Write the road as a height graph $z(x,y)$ over its horizontal corridor.
Let $w=\nabla z$, $H=\nabla^2 z$, and $h=(\cos\psi,\sin\psi)$ for the
horizontal heading $\psi$. With $p=w\cdot h$ and $q=w\cdot(-h_y,h_x)$,
define $A=\sqrt{1+p^2}$ and $D=\sqrt{1+|w|^2}$. The tangent body frame and
spatial velocity are

$$
T=(h_x,h_y,p)/A,\qquad N=(-w_x,-w_y,1)/D,\qquad L=N\times T,
\qquad V=uT+vL.
$$

The horizontal position derivative is $V_{xy}$. The 3D speed for aero
and rolling resistance is $|V|=\sqrt{u^2+v^2}$. The body gravity components
are $g_x=-gT_z$, $g_y=-gL_z$ and $g_n=gN_z$ for positive inward normal
gravity. This projection includes grade and bank together.

The yaw state $r=L\cdot\dot T$ is the spin in the road tangent plane.
The slope changes along the actual XY trajectory at rate
$\dot w=HV_{xy}$. Differentiating the lifted heading gives

$$
\dot\psi=\frac{A^2}{D} r-\frac{q}{D^2}(h\cdot\dot w).
$$

The tangential force balances retain $\dot u=F_x/m+rv$,
$\dot v=F_y/m-ru$ and $\dot r=M_z/I_z$. The connection in $\dot\psi$
keeps these velocity balances in the same rotating tangent basis as the
tyre slips. The $rv$ and $-ru$ terms exchange tangent velocity components
with zero net power.

### Normal force and tyre limits

Differentiating $\dot z=w\cdot V_{xy}$ and projecting the acceleration
on $N$ cancels the horizontal acceleration terms. The required upward
normal acceleration is

$$
a_n = V_{xy}^{\mathsf T} H V_{xy}/D.
$$

A convex crest contributes a negative $a_n$ and a concave compression
contributes a positive $a_n$. The Hessian is evaluated at the current
station and lateral offset. The direction and speed in this expression
come from the vehicle velocity, including lateral motion.

With total and front aerodynamic downforce $A_d$ and $A_f$, static front
fraction $f$, CG height $h_c$, wheelbase $\ell$ and delivered longitudinal
ground force $F_{g,x}$, the loads are

$$
N_{\mathrm{req}}=m(g_n+a_n)+A_d,\qquad
N_f=fm(g_n+a_n)+A_f-(h_c/\ell)F_{g,x},\qquad
N_r=N_{\mathrm{req}}-N_f.
$$

$F_{g,x}$ includes the rotated tyre forces and rolling resistance. The
pitch solver couples this term to the existing axle load-sensitive combined
force ellipses. These equations assume both axles share the representative
tangent frame and neglect pitch and roll inertia from changes in surface
orientation. Normal support and downforce have zero direct tangent work.

A nonpositive $N_{\mathrm{req}}$ reports `loss_of_contact` with zero
delivered support and a signed required load in the diagnostics. Positive
total support can still result in an axle contact limit, in which case the
solver reports the loaded axle and the unsupported axle at zero. A contact
exit during an RK4 stage rolls back the physics substep. The 8 m/s forward
speed floor applies at every varying-road stage. The analytical fixed-plane
implementation also retains its original straight-line and standstill domain.

### Independent checks

The fixed-plane and zero-height-graph implementations produce identical
results in a direct mixed-steering regression. Plane fixtures verify the
rotated gravity vector for uphill, downhill, bank, and combined grade and
bank. A mixed-Hessian fixture checks orthogonality, speed, normal
acceleration and the tangent yaw connection against finite differences at
a nonzero heading and sideslip. Mirrored banked corners produce mirrored
states. Contact fixtures detect loss of total support at an internal stage
and loss of front support with positive total load.

At 31 m/s with the calibrated profile, the independent crest and compression
graphs have longitudinal curvature $\mp0.008$ m⁻¹. Their normal accelerations
are $\mp7.688$ m/s². With air density 1.14 kg/m³ and 0.18 throttle, total loads
are 4.181 kN at the crest and 16.636 kN in compression. The corresponding
front and rear loads are 1.734 and 2.448 kN at the crest and 7.478 and
9.157 kN in compression. The test verifies the pitch balance from delivered
forces and load-limited tyre utilization.

## Dry Spa calibration

The selected profile uses 600 kW effective wheel power and drag areas
of 1.3401 m² closed and 1.0530 m² open. On the two sealed sprint
qualifying laps, powered acceleration RMSE fell from 1.377 to
0.303 m/s² and short speed-trace RMSE fell from 5.277 to 1.803 km/h.
The best fit reached the lower power bound. The strict holdout
acceleration windows were all DRS-open. Braking and cornering demands
frequently exceeded the model's conditional force bounds, so this
profile retains the original tyre and downforce priors.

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

Calibration used the [OpenF1 historical API](https://openf1.org/) with separate
UTC car and position streams. Reported speed and the throttle and brake channels
do not reveal delivered power, battery deployment or brake pressure.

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

## Fitted parameters and uncertainty

| Candidate | Effective wheel power (kW) | Closed drag area (m²) | Open drag area (m²) | Calibration score (m/s²) | Development score (m/s²) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nominal | 700.0 | 1.4000 | 1.1000 | 0.62360 | 0.60266 |
| Power only | 617.952 | 1.4000 | 1.1000 | 0.22497 | 0.16706 |
| **Power and shared drag** | **600.0** | **1.3401** | **1.0530** | **0.21831** | **0.15403** |

The calibration scores acceleration only. Its cornering speeds are far too low,
as [the telemetry comparison](research_results.md#correcting-the-car-in-fast-corners)
shows, and a separate profile addresses that. Another one has its friction refitted on the
measured, banked road. On track files with kerb heights the simulator also applies the
measured slope and an assumed grip of the kerb under each pair of wheels, as described
under [the measured road surface](research_results.md#the-measured-road-surface).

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
(four rows) and −0.022 m/s² for Piastri (six rows).

## Scope of the fit

The strict powered holdout windows were DRS-open. Closed-wing simulation relies
more heavily on the model assumptions. The lower power bound, drag, mass,
deployment and road gradient can compensate for one another. Boolean braking
cannot identify bias, brake pressure or maximum tyre grip. Some reconstructed
lateral and combined demands exceed the conditional bounds. The model omits
individual wheel lock, suspension transients, tyre temperature and wear.

The historical validation and analytical checks cover force balance, energy,
integration step sensitivity, braking, grade, banking and limiting speed.
Use the [reproduction guide](reproducibility.md) to repeat the checks with
a separate output directory.
