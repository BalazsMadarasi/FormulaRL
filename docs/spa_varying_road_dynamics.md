# Varying-road bicycle dynamics

Spa uses the existing calibrated bicycle with 600 kW effective wheel power,
closed DRS and the original tyre, aero, steering actuator and pitch models.
The normal contact constraint acts at the representative CG road location.
The model resolves two tangent-plane velocities and one yaw rate. Suspension,
heave, pitch and roll dynamics are outside its scope. The transition ends
when either axle cannot maintain compressive contact.

## Road coordinates and gravity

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

## Normal force and tyre limits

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

## Independent checks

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

The stage-query test coasts on $z=1.8\sin(0.065x)$ for 2 s from $x=-7$ m
and $u=22$ m/s with aero and rolling resistance disabled. Endpoint position
error against the 1 ms trajectory decreases from $1.31\times10^{-8}$ m
at 50 ms to $8.25\times10^{-10}$ m at 25 ms. At 10 ms it is
$2.12\times10^{-11}$ m and maximum drift in $|V|^2/2+gz$ is
$2.10\times10^{-10}$ J/kg. Holding the derivatives fixed within each 10 ms
substep instead creates 5.62 mm of endpoint position error, 0.00904 m/s of
speed error and 0.18569 J/kg peak drift. This smooth one-dimensional fixture
isolates the effect of refreshing the geometry. Spa queries the road at
each RK4 stage, at the end of the substep, and on both sides of any internal
steering-actuator split.

A fixed-state calibrated mixed steering and pedal benchmark with an internal
steering split measured median substep costs of 320 µs on the flat plane and
353 µs with direct analytical height-graph queries over three 10,000-step
repeats. This comparison excludes track projection, which is measured
separately in the integrated Spa benchmark.

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_vehicle_dynamics.py tests/test_varying_road_dynamics.py
```
