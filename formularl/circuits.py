"""Circuits and drivers of ``configs/circuits.toml``, and laps driven by them."""

import tomllib
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "configs/circuits.toml"
SPLITS = ("train", "development", "holdout")
VEHICLE_PROFILE = "banked"
BASE_CONFIG = ROOT / "configs/training/spa_cornering.toml"
# A lap starts from the planned state, slightly slower so that it is never exceeded.
START_SPEED_SHARE = 0.98


@dataclass(frozen=True)
class Circuit:
    id: str
    name: str
    split: str
    geometry: Path
    plan: Path
    fast_plan: Path | None = None  # With less tyre reserve, for the adaptive driver.
    start_m: float = 0.0
    bounds: list[float] | None = None  # South, west, north, east in degrees.
    crs: str | None = None
    edges: Path | None = None
    positions: Path | None = None
    source: str = ""
    geometry_credit: str = ""  # Shown on the page, with licences.
    elevation: str = ""
    pit_building: str | None = None  # Its name on the map.
    laps: list[dict] = field(default_factory=list)

    @property
    def cache(self) -> Path:
        """Folder of downloaded elevation and map data."""
        return ROOT / "cache/independent" / self.id

    @property
    def recorded(self) -> Path:
        """Folder of laps driven by ``scripts.record_laps``."""
        return ROOT / "outputs/laps" / self.id


@dataclass(frozen=True)
class Driver:
    id: str
    name: str
    checkpoint: Path | None = None  # Without one a numerical controller drives.
    adaptive: bool = False  # With a checkpoint, the policy drives for believed grip.
    circuits: tuple[str, ...] | None = None  # The only ones it can drive, if limited.

    def plan(self, circuit: Circuit) -> Path:
        """The numerical adaptive driver can use a faster plan than the others."""
        fast = self.adaptive and self.checkpoint is None
        return (fast and circuit.fast_plan) or circuit.plan

    def drives(self, circuit: Circuit) -> bool:
        return self.circuits is None or circuit.id in self.circuits


def _table(kind: str) -> dict:
    return tomllib.loads(REGISTRY.read_text(encoding="utf-8"))[kind]


def load_circuits() -> dict[str, Circuit]:
    circuits = {}
    for key, row in _table("circuits").items():
        for name in ("geometry", "plan", "fast_plan", "edges", "positions"):
            if name in row:
                row[name] = ROOT / row[name]
        circuits[key] = Circuit(id=key, **row)
        if circuits[key].split not in SPLITS:
            raise ValueError(f"{key} needs a split of {SPLITS}.")
    return circuits


def load_circuit(name: str) -> Circuit:
    circuits = load_circuits()
    if name not in circuits:
        raise ValueError(f"Unknown circuit {name!r}. Listed: {', '.join(circuits)}.")
    return circuits[name]


def load_drivers() -> dict[str, Driver]:
    drivers = {}
    for key, row in _table("drivers").items():
        if "checkpoint" in row:
            row["checkpoint"] = ROOT / row["checkpoint"]
        if "circuits" in row:
            row["circuits"] = tuple(row["circuits"])
        drivers[key] = Driver(id=key, **row)
    return drivers


def make_env(circuit: Circuit):
    """The scalar reference environment of a circuit with the current vehicle."""
    from formularl.training_config import load_config, make_driving_env

    config = replace(
        load_config(BASE_CONFIG),
        vehicle_profile=VEHICLE_PROFILE,
        drs=True,
        spa_geometry_path=str(circuit.geometry),
        spa_plan_path=str(circuit.plan),
    )
    return make_driving_env(config, evaluation=True)


def make_policy(driver: Driver, circuit: Circuit, env) -> Callable:
    """Action of a driver from the observation and public state of ``env``."""
    policy = None
    if driver.checkpoint is not None:
        from formularl.training import load_policy

        model, normalizer = load_policy(driver.checkpoint, device="cpu")[:2]

        def policy(observation):
            normal = normalizer.normalize_obs(observation)
            return model.predict(normal, deterministic=True)[0]

        if not driver.adaptive:
            return lambda observation, _: policy(observation)
    from formularl.batch_env import BatchDynamics

    dynamics = BatchDynamics(env.track, env.parameters, env.road)
    if not driver.adaptive:
        from formularl.limit_controller import LimitController

        controller = LimitController(dynamics, env.racing_plan)
        return lambda _, info: controller.action(info)
    from formularl.adaptive_driver import AdaptiveDriver
    from formularl.spa_racing_plan import RacingPlan

    path = driver.plan(circuit)
    adaptive = AdaptiveDriver(
        dynamics,
        RacingPlan.load(path),
        path,
        policy=policy,
    )
    return lambda observation, info: adaptive.action(info, observation)


def flying_start(env, station_m: float) -> dict:
    """Reset options on the racing plan at a station, at nearly its speed."""
    plan = env.racing_plan
    station = station_m % plan.period
    offset, heading = plan.course(station)
    error = heading - env.track.frame(station).heading_rad
    return {
        "start_station_m": station,
        "lateral_offset_m": float(offset),
        "heading_error_rad": float(np.arctan2(np.sin(error), np.cos(error))),
        "speed_mps": float(START_SPEED_SHARE * plan.target_speed(station)),
    }


def drive(env, policy, options: dict) -> Iterator[dict]:
    """Rows of one lap in the format of recorded trajectories, as they happen."""
    from formularl.training_eval import _trajectory_row

    observation, info = env.reset(seed=0, options=options)
    yield _trajectory_row(info)
    ended = False
    while not ended:
        action = policy(observation, info)
        observation, reward, terminated, truncated, info = env.step(action)
        yield _trajectory_row(info, action, reward)
        ended = terminated or truncated
