"""Vectorized physics, minimum-time planning and control on an undulating oval."""

from copy import copy
from dataclasses import replace
from math import pi

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from formularl import adaptive_driver, racing
from formularl.adaptive_driver import AdaptiveDriver
from formularl.batch_env import OUTCOMES, BatchDynamics, BatchSpaEnv
from formularl.driving_env import SPA_PLAN_OBSERVATION_FIELDS, FormulaDrivingEnv
from formularl.limit_controller import LimitController
from formularl.limit_imitation import Fleet, HiddenRoads, mirror_map
from formularl.spa_minimum_time import (
    MinimumTimeSettings,
    envelope_limits,
    footprint_residuals,
    minimum_time_plan,
    steerable_curvature,
)
from formularl.spa_racing_line import (
    Footprint,
    StationGrid,
    geometry_report,
    smoothest_line,
)
from formularl.spa_racing_plan import RacingPlan
from formularl.spa_speed_profile import profile_report, solve_profile, track_envelope
from formularl.spa_track import SpaTrack
from formularl.training import run_metadata
from formularl.training_config import PROFILE_FILES, TrainingConfig, profile_path
from formularl.vehicle_dynamics import Control, VehicleState
from formularl.vehicle_forces import VehicleParameters
from scripts.build_provisional_track import build as build_provisional

KERBS = {
    "kerb_rise_offsets_m": [0.0, 0.25, 0.5, 0.75, 1.0],
    "kerbs": [
        {
            "side": side,
            "start_m": start,
            "stop_m": start + 260.0,
            "width_m": 1.0,
            "rise_m": rise,
        }
        for side, start, rise in (
            ("left", 40.0, [0.0, 0.02, 0.04, 0.06, 0.08]),
            ("right", 300.0, [0.0, 0.0, 0.01, 0.0, -0.01]),
            ("left", 640.0, [0.0, 0.01, 0.02, 0.02, 0.02]),
        )
    ],
}


@pytest.fixture(
    scope="module",
    params=[((), False), (((0.15, 0.35), (0.95, 0.03)), False), ((), True)],
    ids=["closed", "drs", "banked-kerbs"],
)
def track(request):
    return oval(*request.param)


def oval(zones=(), banked=False, length=260, width=110, start=0.0):
    angle = start + np.linspace(0, 2 * pi, 4001)
    x, y = length * np.cos(angle), width * np.sin(angle)
    arc = np.r_[0, np.cumsum(np.hypot(np.diff(x), np.diff(y)))]
    station = np.linspace(0, arc[-1], 401)
    angle = np.interp(station, arc, angle)
    positions = np.c_[
        length * np.cos(angle),
        width * np.sin(angle),
        3 * np.sin(angle) + np.cos(3 * angle),
    ]
    profiles = np.c_[6 + np.cos(angle), -6 + 0.5 * np.sin(angle), 0 * angle]
    if banked:
        profiles[:, 2] = -0.04 + 0.02 * np.cos(2 * angle)
    positions[-1], profiles[-1] = positions[0], profiles[0]
    coefficients = CubicSpline(station, positions, bc_type="periodic").c
    track = SpaTrack(
        {
            "xyz_coefficients": np.pad(
                coefficients.transpose(1, 2, 0), ((0, 0), (0, 0), (2, 0))
            ),
            "profile_coefficients": CubicSpline(
                station, profiles, bc_type="periodic"
            ).c.transpose(1, 2, 0),
            "reference_station_m": station,
            "evidence_reference_station_m": np.array([0.0]),
            "evidence_codes": np.array([[1, 0, 0]], dtype=np.uint8),
        },
        {
            "geometry_sha256": "undulating oval",
            "simulation_horizontal_length_m": station[-1],
            "reference_3d_length_m": station[-1],
            "max_projection_curvature_inv_m": 0.03,
            "min_centerline_station_metric": 0.9,
            **(KERBS if banked else {}),
        },
        historical_bank=banked,
    )
    track.drs_zones = tuple(
        (opens * track.length_m, closes * track.length_m) for opens, closes in zones
    )
    return track


@pytest.fixture(scope="module")
def plan(track, tmp_path_factory):
    env = FormulaDrivingEnv(track)
    return minimum_time_plan(
        track,
        env.parameters,
        env.road,
        0.93,
        tmp_path_factory.mktemp("plan"),
        settings=MinimumTimeSettings(iterations=12),
    )


def test_vectorized_transitions_match_the_scalar_environment(track, plan):
    track = copy(track)
    track.grip_patches = ((50.0, 330.0, 0.8), (0.9 * track.length_m, 20.0, 0.7))
    scalar = FormulaDrivingEnv(track, racing_plan=plan, reward_mode="progress-v1")
    rng = np.random.default_rng(5)
    count, section = 8, 250.0
    noise = np.linspace(0, 1, count)
    starts = np.column_stack(
        (
            rng.uniform(0, track.length_m, count),
            rng.uniform(-1, 1, count),
            rng.uniform(-0.04, 0.04, count),
            rng.uniform(12, 30, count),
        )
    )
    batch = BatchSpaEnv(
        track,
        scalar.parameters,
        scalar.road,
        count,
        plan=plan,
        section_length_m=section,
    )
    batch.place(np.arange(count), *starts.T)
    driver = LimitController(batch.dynamics, plan)
    first = batch.observe()
    actions, observations, rewards, states = [], [], [], []
    outcome, finish = np.zeros(count, dtype=int), np.full(count, np.nan)
    while (outcome == 0).any() and len(actions) < 600:
        action = driver.act(batch.state, batch.point)
        action = np.clip(
            action + noise[:, None] * rng.uniform(-1, 1, (count, 2)), -1, 1
        )
        actions.append(action.astype(np.float32))
        reward, ended, times = batch.advance(actions[-1])
        new = (outcome == 0) & (ended > 0)
        outcome[new], finish[new] = ended[new], times[new]
        observations.append(batch.observe())
        rewards.append(reward)
        states.append(batch.state.copy())
    reached = set()
    for car, (station, lateral, heading, speed) in enumerate(starts):
        observation, _ = scalar.reset(
            options={
                "start_station_m": station,
                "lateral_offset_m": lateral,
                "heading_error_rad": heading,
                "speed_mps": speed,
                "section_length_m": section,
            }
        )
        np.testing.assert_allclose(first[car], observation, atol=2e-6)
        for step, action in enumerate(actions):
            observation, reward, terminated, _, info = scalar.step(action[car])
            np.testing.assert_allclose(states[step][:, car], info["state"], atol=1e-7)
            np.testing.assert_allclose(observations[step][car], observation, atol=2e-6)
            assert rewards[step][car] == pytest.approx(reward, abs=1e-6)
            if terminated:
                break
        assert OUTCOMES[outcome[car]] == info["outcome"]
        if info["section_time_s"] is not None:
            assert finish[car] == pytest.approx(info["section_time_s"], abs=1e-8)
        reached.add(info["outcome"])
    # The noise sweep must exercise both successful and failed terminations.
    assert "section_complete" in reached and len(reached) > 1


def test_grip_patches_act_on_the_car_and_stay_hidden(track, plan):
    env = FormulaDrivingEnv(track, racing_plan=plan)
    fast = np.sqrt(np.interp(100.0, plan.station, plan.speed_squared))
    states, points = [], []
    for patches in ((), ((50.0, 330.0, 0.6),)):
        slippery = copy(track)
        slippery.grip_patches = patches
        batch = BatchSpaEnv(slippery, env.parameters, env.road, 2, plan=plan)
        batch.grip[1] = 0.6
        batch.place(
            np.arange(2), np.full(2, 100.0), *np.zeros((2, 2)), np.full(2, fast)
        )
        points.append(batch.point.height)
        batch.advance(np.tile((0.6, 0.0), (2, 1)))
        states.append(batch.state)
        assert batch.dynamics.share == 1
    np.testing.assert_array_equal(points[0], points[1])
    dry, patched = states
    # A patch and a car on a poor road are the same thing.
    np.testing.assert_allclose(patched[:, 0], dry[:, 1], atol=1e-12)
    assert abs(patched[5, 0]) < 0.9 * abs(dry[5, 0])


def test_wing_opens_only_in_zones_and_closes_for_braking(track, plan):
    s = track.length_m * np.array([0.14, 0.2, 0.36, 0.96, 0.02, 1.02, 0.04])
    inside = np.array([0, 1, 0, 1, 1, 1, 0], dtype=bool) & bool(track.drs_zones)
    np.testing.assert_array_equal(track.in_drs_zone(s), inside)
    env = FormulaDrivingEnv(track)
    dynamics = BatchSpaEnv(track, env.parameters, env.road, 1).dynamics
    np.testing.assert_array_equal(dynamics.wing_open(s, 0 * s), inside)
    assert not dynamics.wing_open(s, 0 * s - 0.1).any()
    # A plan is only valid for the wing states it was certified with.
    other = copy(track)
    other.drs_zones = () if track.drs_zones else ((0.0, 50.0),)
    with pytest.raises(ValueError, match="racing plan"):
        FormulaDrivingEnv(other, racing_plan=plan)


def test_plans_may_climb_faster_than_the_engine_can_hold(track):
    env = FormulaDrivingEnv(track)
    weak = replace(env.parameters, max_wheel_power_w=250_000.0)
    limits, envelope = envelope_limits(0.9), track_envelope(track)

    def hill(count):
        line = StationGrid(track, count, 40, Footprint()).line(np.zeros(40))
        tangent = line.tangent.copy()
        along = line.station / track.length_m
        tangent[:, 2] = 0.4 * np.exp(-(((along - 0.25) / 0.04) ** 2))
        return replace(line, tangent=tangent)

    held, free = (
        solve_profile(
            hill(400),
            weak,
            env.road,
            limits,
            None,
            0.5,
            local=True,
            envelope_type=envelope,
            slowing=slowing,
        )
        for slowing in (False, True)
    )
    assert free.time_s < held.time_s - 0.1
    # On the climb the car is slowing down with the engine at full power.
    climb = slice(96, 108)
    assert (free.speed[climb] > held.speed[climb] + 1).all()
    assert (free.acceleration[climb] < 0).any()
    report = profile_report(
        free, hill(400), hill(1600), weak, env.road, limits, envelope
    )
    assert max(report["peak_front_utilization"], report["peak_rear_utilization"]) < 0.91


def test_force_reserve_acts_locally_and_reuses_unchanged_tables(track):
    env = FormulaDrivingEnv(track)
    line = StationGrid(track, 600, 40, Footprint()).line(np.zeros(40))

    def solve(**options):
        return solve_profile(
            line,
            env.parameters,
            env.road,
            envelope_limits(0.9),
            None,
            0.5,
            local=True,
            envelope_type=track_envelope(track),
            slowing=True,
            **options,
        )

    plain, cache = solve(), {}
    np.testing.assert_array_equal(solve(cache=cache).speed, plain.speed)
    slowest = 2 * int(np.argmin(plain.speed))
    reserve = np.zeros(len(line.station))
    reserve[np.arange(slowest - 2, slowest + 3) % len(reserve)] = 0.2
    held = solve(reserve=reserve, cache=cache)
    np.testing.assert_array_equal(solve(reserve=reserve).speed, held.speed)
    assert held.speed[slowest // 2] < plain.speed[slowest // 2]
    assert (held.speed <= plain.speed + 1e-9).all()
    assert held.speed.max() == pytest.approx(plain.speed.max(), abs=0.5)


def test_fast_footprint_check_agrees_with_the_audit(track):
    env = FormulaDrivingEnv(track)
    dynamics = BatchSpaEnv(track, env.parameters, env.road, 1).dynamics
    footprint = Footprint()
    grid = StationGrid(track, 600, 40, footprint)
    line = grid.line(2 * np.sin(np.arange(40)))
    rooms = footprint_residuals(grid, line, footprint, dynamics)
    audit = geometry_report(grid, line, footprint)["min_footprint_margin_residual_m"]
    assert min(room.min() for room in rooms) == pytest.approx(audit, abs=1e-3)


def test_limit_controller_drives_the_optimized_plan(track, plan):
    history = plan.metadata["merit_history_s"]
    assert history[-1] < history[0]
    assert plan.metadata["profile"]["force_feasible"]
    env = FormulaDrivingEnv(track, racing_plan=plan)
    batch = BatchSpaEnv(track, env.parameters, env.road, 1, plan=plan)
    driver = LimitController(batch.dynamics, plan)
    _, info = env.reset()
    done, worst, peak = False, 0.0, 0.0
    while not done:
        _, _, terminated, truncated, info = env.step(driver.action(info))
        done = terminated or truncated
        peak = max(peak, info["peak_rear_utilization"])
        if info["elapsed_s"] > 6 and info["projection_valid"]:
            offset = plan.course(info["station_m"])[0]
            worst = max(worst, abs(info["lateral_m"] - offset))
    assert info["outcome"] == "lap_complete"
    # The launch starts five metres off the line; tracking is judged after the merge.
    assert worst < 0.25
    assert peak > 0.93
    # The only allowance over the flying plan is the 15 m/s launch.
    assert info["lap_time_s"] < plan.cumulative_time[-1] + 3.0


def test_every_station_of_a_hairpin_has_a_trim(tmp_path):
    """A stalled solve leaves gains that are noise and lose the car in the corner."""
    track = oval(length=170, width=55, start=pi / 2)
    env = FormulaDrivingEnv(track)
    plan = minimum_time_plan(
        track,
        env.parameters,
        env.road,
        0.95,
        tmp_path / "plan",
        settings=MinimumTimeSettings(iterations=6),
    )
    assert np.abs(plan.curvature).max() > 0.04
    batch = BatchSpaEnv(track, env.parameters, env.road, 16, plan=plan)
    driver = LimitController(batch.dynamics, plan)
    assert driver.trim_residual.max() < 0.05
    batch.seed(4)
    batch.reset()
    outcome = np.zeros(16, dtype=int)
    while (outcome == 0).all():
        outcome = batch.advance(driver.act(batch.state, batch.point))[1]
        assert not np.isin(outcome, (3, 4, 5, 6, 7)).any()


@pytest.fixture(scope="module")
def adaptive(track, plan, tmp_path_factory):
    """An adaptive driver of the nominal car, with its library solved once."""
    path = next(
        file
        for file in tmp_path_factory.getbasetemp().glob("plan*/tyre-93/plan.npz")
        if RacingPlan.load(file).metadata["plan_sha256"] == plan.metadata["plan_sha256"]
    )
    env = FormulaDrivingEnv(track, racing_plan=plan)
    dynamics = BatchDynamics(track, env.parameters, env.road)
    cache, adaptive_driver.CACHE = (
        adaptive_driver.CACHE,
        tmp_path_factory.mktemp("cache"),
    )
    yield lambda **options: AdaptiveDriver(dynamics, plan, path, **options)
    adaptive_driver.CACHE = cache


def test_adaptive_driver_finds_poor_grip_and_drives_for_it(track, plan, adaptive):
    env = FormulaDrivingEnv(track, racing_plan=plan)
    driver = adaptive()
    times = []
    for grip in (1.0, 0.85):
        env.road = replace(env.road, grip=grip)
        _, info = env.reset()
        done = False
        while not done:
            _, _, terminated, truncated, info = env.step(driver.action(info))
            done = terminated or truncated
        assert info["outcome"] == "lap_complete"
        assert driver.grip[0] == pytest.approx(grip, abs=0.03)
        times.append(info["lap_time_s"])
    assert times[1] > times[0] + 0.5


def _laps(track, plan, driver, count, noise=0.0, car=None):
    """One car over some laps, and what the driver believed at every decision."""
    env = FormulaDrivingEnv(track)
    batch = BatchSpaEnv(track, car or env.parameters, env.road, 1, plan=plan)
    start = (0.0, *plan.course(0.0)[:1], 0.0, 0.9 * np.sqrt(plan.speed_squared[0]))
    batch.place(np.arange(1), *(np.array([float(value)]) for value in start))
    batch.goal[:] = count * track.length_m
    rng, seen, outcome = np.random.default_rng(0), [], np.zeros(1, dtype=int)
    while not outcome.any():
        state = batch.state + noise * rng.normal(size=(7, 1))
        action = driver.act(state, batch.point)
        seen.append((batch.progress[0], driver.grip[0]))
        outcome = batch.advance(action)[1]
    return OUTCOMES[outcome[0]], np.array(seen)


def test_adaptive_driver_remembers_a_slippery_stretch(track, plan, adaptive):
    slippery = copy(track)
    begin, stop = 0.45 * track.length_m, 0.6 * track.length_m
    slippery.grip_patches = ((begin, stop, 0.85),)
    driver = adaptive()
    outcome, seen = _laps(slippery, plan, driver, 2)
    assert outcome == "lap_complete"
    place = np.mod(seen[:, 0], track.length_m)
    inside = (place > begin + 60) & (place < stop - 20)
    assert np.median(seen[inside, 1]) == pytest.approx(0.85, abs=0.04)
    # Ahead of the stretch the driver now expects it, and full grip before it.
    nodes = driver.controller.nodes
    ahead = driver.belief.ahead(np.array([begin - 100]), nodes)[0]
    assert ahead[int(150 / adaptive_driver.NODE_M)] < 0.92 < ahead[0]
    driver.controller.expect(np.array([begin - 100]), ahead[None])
    assert driver.controller.cut.min() < 0.999


def test_controller_takes_over_from_a_policy_in_trouble(track, plan, adaptive):
    env = FormulaDrivingEnv(track)
    cars = BatchSpaEnv(track, env.parameters, env.road, 2, plan=plan)
    cars.reset()
    pose = np.zeros(2), np.full(2, plan.offset[0]), np.zeros(2)
    cars.place(
        np.arange(2), *pose, np.sqrt(plan.speed_squared[0]) * np.array([0.8, 1.2])
    )
    seen = []

    def policy(observation):
        seen.append(observation)
        return np.full((2, 2), 0.123)

    observation = cars.observe()
    actions = []
    for driver in (adaptive(), adaptive(policy=policy)):
        driver.reset(2)
        actions.append(driver.act(cars.state, cars.point, observation))
    np.testing.assert_allclose(actions[1][0], 0.123)
    np.testing.assert_array_equal(actions[1][1], actions[0][1])
    # Before it knows the road, the driver asks the policy for less than the plan.
    target = SPA_PLAN_OBSERVATION_FIELDS.index("plan_target_speed")
    assert (seen[0][:, target] < observation[:, target]).all()


def test_adaptive_driver_tells_soft_tyres_and_noise_from_poor_grip(
    track, plan, adaptive
):
    noise = np.array([0.03, 0.03, 0.002, 0.08, 0.08, 0.006, 0.001])
    car = adaptive_driver._with_stiffness(VehicleParameters(), 0.8)
    for options in ({"car": car}, {"noise": noise[:, None]}):
        exact = "noise" not in options
        driver = adaptive(sensor_noise=None if exact else noise)
        outcome, seen = _laps(track, plan, driver, 1, **options)
        assert outcome == "lap_complete"
        assert np.median(seen[len(seen) // 2 :, 1]) > 0.97


def test_line_start_and_steering_limit(track):
    """The linear program starts inside the corridor. Lock bounds the radius."""
    grid, footprint = StationGrid(track, 300, 60, Footprint()), Footprint()
    offset = grid.basis[0] @ smoothest_line(grid, footprint)
    lower, upper = grid.corridor(footprint)
    assert np.all((offset >= lower - 1e-6) & (offset <= upper + 1e-6))
    parameters = VehicleParameters()
    radius = 1 / steerable_curvature(parameters)
    assert radius > parameters.wheelbase_m / np.tan(parameters.max_steering_angle_rad)


def test_vectorized_environment_resets_finished_cars(track):
    env = FormulaDrivingEnv(track)
    batch = BatchSpaEnv(track, env.parameters, env.road, 16, time_limit_s=0.5)
    batch.seed(3)
    batch.reset()
    for _ in range(10):
        observation, _, done, infos = batch.step(np.zeros((16, 2)))
    assert done.all()
    assert all(info["TimeLimit.truncated"] for info in infos)
    assert not np.array_equal(infos[0]["terminal_observation"], observation[0])
    np.testing.assert_array_equal(batch.elapsed, 0)


def test_vectorized_training_requires_its_supported_task():
    with pytest.raises(ValueError, match="vectorized simulator"):
        TrainingConfig(vec_env="batch")
    with pytest.raises(ValueError, match="Planned starts"):
        TrainingConfig(circuit="spa", plan_start_fraction=0.5)


def test_every_vehicle_profile_loads_and_is_fingerprinted():
    hashes = run_metadata(TrainingConfig(), "cpu")["source_sha256"]
    for profile, filename in PROFILE_FILES.items():
        VehicleParameters.load(profile_path(profile))
        assert f"configs/{filename}" in hashes


def test_controller_lifts_only_when_drifting_towards_an_edge(track, plan):
    env = FormulaDrivingEnv(track)
    dynamics = BatchSpaEnv(track, env.parameters, env.road, 1, plan=plan).dynamics
    driver = LimitController(dynamics, plan)
    # Three cars at planned speed halfway to the left edge: leaving the line,
    # returning to it, and one on the line.
    station = np.full(3, 300.0)
    x, y, heading = driver._pose(station)
    offset = driver._line(station)[0]
    room = driver.room[int(300.0 / driver.spacing), 0]
    side = np.array([0.5, 0.5, 0.0]) * room
    angle = np.array([0.05, -0.05, 0.0])
    x, y = x - np.sin(heading) * side, y + np.cos(heading) * side
    speed = np.sqrt(np.interp(station, plan.station, plan.speed_squared))
    zero = np.zeros(3)
    state = np.stack((x, y, heading + angle, speed, zero, zero, zero))
    point = dynamics.project(x, y, station)
    np.testing.assert_allclose(point.lateral - offset, side, atol=0.05)
    risk = driver._drift_risk(state, point)
    assert risk[0] > 0.5 and not risk[1:].any()
    pedal = driver.act(state, point)[:, 1]
    assert pedal[0] < min(pedal[1:]) - 0.2


@pytest.mark.parametrize("kerb_grip", [1.0, 0.7])
def test_kerb_forces_agree_and_follow_the_loaded_wheel(track, kerb_grip):
    if not track.has_kerb_surface:
        pytest.skip("Needs a track with kerb heights")
    track = copy(track)
    track.kerb_grip = kerb_grip
    env = FormulaDrivingEnv(track)
    dynamics = BatchDynamics(track, env.parameters, env.road)
    station = 160.0
    frame = track.frame(station)
    speed, heading = 40.0, np.arctan2(frame.tangent_y, frame.tangent_x)
    lateral_rate = {}
    for beyond in (-0.1, 0.5):
        lateral = frame.left_limit_m - 1.0 + beyond
        surface = track.surface(station, lateral)
        road = surface.height_derivatives + track.kerb_at(surface.frame, lateral)
        assert len(road) == (9 if beyond > 0 else 5)
        for turn in (-0.4, 0.4):
            state = VehicleState(
                *surface.position[:2], heading, speed, 0.1, turn, 0.02 * turn
            )
            rates, _ = env.model.evaluate(
                state, Control(throttle=0.3), env.road, height_derivatives=road
            )
            point = dynamics.project(
                *(np.array([value]) for value in (*state[:2], station))
            )
            batch, _ = dynamics.rates(
                np.array(state)[:, None],
                np.array([0.3]),
                point.height,
                np.array([False]),
            )
            np.testing.assert_allclose(batch[:6, 0], rates[:6], atol=1e-9)
            lateral_rate[beyond, turn] = rates.v_mps
    # A left kerb that rises outward pushes to the right, and more so in a right
    # turn, when the left wheels carry the load.
    push = [lateral_rate[0.5, turn] - lateral_rate[-0.1, turn] for turn in (-0.4, 0.4)]
    if kerb_grip == 1:
        assert push[0] < 2 * push[1] < 0


def test_plans_avoid_the_high_part_of_a_kerb(track):
    if not track.has_kerb_surface:
        pytest.skip("Needs a track with kerb heights")
    footprint = Footprint(kerb_use_m=0.7)
    # The first kerb reaches the 5 cm limit 0.625 m out, the flat one never does.
    assert footprint.margins(track, 160.0)[1] == pytest.approx(-0.625)
    assert footprint.margins(track, 420.0)[0] == pytest.approx(-0.7)


def test_fleet_steps_and_labels_every_circuit_like_its_own_environment(track, plan):
    env = FormulaDrivingEnv(track)

    def cars(count, seed):
        batch = BatchSpaEnv(track, env.parameters, env.road, count, plan=plan)
        batch.seed(seed)
        return batch

    alone = cars(5, 1)
    driver = LimitController(alone.dynamics, plan)
    fleet = Fleet([cars(3, 0), cars(5, 1)])
    np.testing.assert_array_equal(fleet.reset()[3:], alone.reset())
    for _ in range(4):
        labels = fleet.labels()
        np.testing.assert_array_equal(labels[3:], driver.act(alone.state, alone.point))
        observation, done, infos = fleet.step(labels)
        expected, *_ = alone.step(labels[3:])
        np.testing.assert_array_equal(observation[3:], expected)
    assert len(done) == len(infos) == 8


def test_hidden_roads_teach_driving_for_the_grip_that_a_driver_could_know(
    track, plan, adaptive
):
    env = FormulaDrivingEnv(track)
    cars = BatchSpaEnv(
        track,
        env.parameters,
        env.road,
        40,
        plan=plan,
        section_length_m=300.0,
        plan_speed_starts=1.0,
    )
    cars.seed(0)
    known = adaptive().controller
    library = known.speeds, known.pushes, known.tables, known.braking
    fleet = Fleet([cars], [HiddenRoads(cars, library, 0)])
    observation = fleet.reset()
    road, target = (
        fleet.roads[0],
        SPA_PLAN_OBSERVATION_FIELDS.index("plan_target_speed"),
    )
    planned = cars.observe()
    usual = (cars.grip == 1) & (road.factor == 1).all(axis=0) & (road.error == 0)
    assert 0 < usual.sum() < 40
    # The library holds the plan as its fastest entry.
    np.testing.assert_allclose(observation[usual], planned[usual], atol=2e-4)
    poor = cars.grip < 0.85
    assert (observation[poor, target] < planned[poor, target] - 0.01).all()
    outcomes = []
    for _ in range(300):
        _, done, infos = fleet.step(fleet.labels())
        outcomes += [infos[i]["outcome"] for i in np.flatnonzero(done)]
    assert len(outcomes) > 40
    assert outcomes.count("section_complete") >= 0.95 * len(outcomes)


def test_mirror_map_matches_a_reflected_circuit(tmp_path):
    angle = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    radius = 200 + 50 * np.cos(angle) + 25 * np.sin(2 * angle)
    x, y = radius * np.cos(angle), radius * np.sin(angle)
    cars, station = [], np.linspace(20, 1100, 30)
    rng = np.random.default_rng(2)
    lateral, heading = rng.uniform(-1.5, 1.5, 30), rng.uniform(-0.05, 0.05, 30)
    motion = rng.uniform(-1, 1, (3, 30)) * [[1.0], [0.3], [0.05]]
    for side in (1, -1):
        # Columns three and four hold the right and the left width.
        widths = np.tile((6.0, 8.0)[::side], (400, 1))
        edges, output = tmp_path / f"{side}.csv", tmp_path / f"{side}.npz"
        np.savetxt(edges, np.c_[x, side * y, widths], delimiter=",")
        build_provisional(None, 6.0, output, "synthetic", edges=edges)
        track = SpaTrack.load(output)
        env = FormulaDrivingEnv(track)
        s = np.linspace(0, track.length_m, 600)
        offset = side * np.sin(2 * np.pi * s / track.length_m)
        profile = np.full(len(s), 900.0) + 100 * np.cos(2 * np.pi * s / track.length_m)
        frames = [track.frame(v) for v in s[:-1]]
        course = np.unwrap([np.arctan2(f.tangent_y, f.tangent_x) for f in frames])
        bend = np.array([f.curvature_inv_m for f in frames])
        batch = BatchSpaEnv(
            track,
            env.parameters,
            env.road,
            30,
            plan=RacingPlan(
                s,
                offset,
                np.r_[course, course[0] + 2 * np.pi * side],
                np.r_[bend, bend[0]],
                profile,
                np.linspace(0, 40, len(s)),
                {},
                np.full(len(s) - 1, 2.0),
            ),
        )
        batch.reset()
        batch.place(
            np.arange(30), station, side * lateral, side * heading, np.full(30, 30.0)
        )
        batch.state[4:] = side * motion
        cars.append(batch.observe())
    order, signs = mirror_map()
    np.testing.assert_allclose(cars[0][:, order] * signs, cars[1], atol=2e-3)
    np.testing.assert_array_equal(order[order], np.arange(len(order)))


def test_wake_and_contact_follow_the_position_of_the_rival():
    drag, downforce = racing.wake(np.array([5.3, 10.0, 20.0, 10.0, -8.0]), np.zeros(5))
    assert drag[0] == pytest.approx(0.79)
    np.testing.assert_allclose(downforce[1:3], (0.85, 0.95), atol=0.002)
    assert drag[4] == downforce[4] == 1
    assert racing.wake(np.array([10.0]), np.array([4.0]))[0][0] > 0.99
    car = np.zeros((3, 1))
    for pose, hit in (
        ((5.5, 0.0, 0.0), True),
        ((5.7, 0.0, 0.0), False),
        ((0.0, 1.9, 0.0), True),
        ((0.0, 2.1, 0.0), False),
        # Turned across, the car reaches further sideways and less far ahead.
        ((0.0, 3.7, pi / 2), True),
        ((3.9, 0.0, pi / 2), False),
    ):
        assert racing.touching(car, np.array(pose)[:, None])[0] == hit
        assert racing.touching(np.array(pose)[:, None], car)[0] == hit


def _race(track, plan, races, looks=True):
    """Races behind slower cars: every state, and which cars touched."""
    env, cars = FormulaDrivingEnv(track), 2 * races
    race = racing.Race(track, env.parameters, env.road, cars, plan=plan)
    race.reset()
    station = np.repeat(np.arange(races) * track.length_m / 4, 2)
    station = station + np.tile((15, 0), races)
    offset, course, squared = (
        np.interp(station, plan.station, v)
        for v in (plan.offset, plan.heading, plan.speed_squared)
    )
    _, _, x, y, *_ = race.dynamics.centerline(station)
    heading = np.angle(np.exp(1j * (course - np.arctan2(y, x))))
    race.place(np.arange(cars), station, offset, heading, 0.85 * np.sqrt(squared))
    race.goal[:] = 10 * track.length_m
    driver = racing.RaceDriver(race.dynamics, plan)
    driver.reset(cars, np.tile((0.8, 1.0), races))
    if not looks:
        driver._decide = lambda state, point: None
    states, touched = [], np.zeros(cars, dtype=bool)
    for _ in range(160):
        _, outcome, _ = race.advance(driver.act(race.state, race.point))
        touched |= race.contact()
        assert not (looks and outcome.any())
        states.append(race.state)
    return np.array(states), touched


def test_race_driver_does_not_run_into_a_slower_car(track, plan):
    states, touched = _race(track, plan, 4)
    assert not touched.any()
    assert _race(track, plan, 4, looks=False)[1].any()
    # Equal starts repeat exactly, whatever other races run at the same time.
    np.testing.assert_array_equal(_race(track, plan, 1)[0], states[:, :, :2])
