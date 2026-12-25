"""Serve the built viewer and simulate laps live for it, on this computer only.

    python -m scripts.live_server

``/api/live`` runs the scalar reference simulator with the chosen driver and sends one
server-sent event per 50 ms decision, in the columns of a recorded lap. Closing the
connection ends the simulation, also while its driver is still being prepared.
``npm run dev`` forwards ``/api`` here as well.
"""

import argparse
import json
import logging
import os
import time
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import closing
from dataclasses import replace
from functools import lru_cache, partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import parse_qs, urlsplit

from formularl.circuits import (
    ROOT,
    drive,
    flying_start,
    load_circuits,
    load_drivers,
    make_env,
    make_policy,
)
from formularl.driving_env import CONTROL_DT_S

PORT = 8765
GRIPS = (1.0, 0.97, 0.94, 0.88)
HOSTS = {"127.0.0.1", "localhost"}
COLUMNS = (
    "elapsed_s",
    "station_m",
    "progress_m",
    "x_m",
    "y_m",
    "z_m",
    "heading_rad",
    "body_forward_z",
    "normal_x",
    "normal_y",
    "normal_z",
    "speed_mps",
    "speed_xyz_mps",
    "steering_rad",
    "throttle",
    "brake",
    "drs",
    "front_utilization",
    "rear_utilization",
    "min_front_normal_n",
    "min_rear_normal_n",
    "left_clearance_m",
    "right_clearance_m",
    "outcome",
    "physics_status",
    "projection_status",
    "projection_valid",
)
# Drivers are prepared once and may keep state, so one lap runs at a time.
running = Lock()
RELOAD_S = 3.0  # Time for the lap of a reloaded page to notice that it was closed.
WAIT_S = 0.5  # Between signs of life while a driver is prepared.
# Preparing outlives a closed page, so that the work is not lost.
builders = ThreadPoolExecutor(2)


def available() -> dict[str, list]:
    """Drivers that can run now, for each circuit with its files."""
    drivers = [
        d
        for d in load_drivers().values()
        if d.checkpoint is None or d.checkpoint.is_dir()
    ]
    return {
        c.id: [d for d in drivers if d.drives(c)]
        for c in load_circuits().values()
        if c.geometry.is_file() and c.plan.is_file()
    }


def prepare(circuit_id: str, driver_id: str):
    """The driver of a circuit. Building a controller takes some seconds."""
    circuit = load_circuits()[circuit_id]
    with make_env(circuit) as env:
        return make_policy(load_drivers()[driver_id], circuit, env)


@lru_cache(maxsize=8)
def preparing(circuit_id: str, driver_id: str) -> Future:
    return builders.submit(prepare, circuit_id, driver_id)


def live_rows(circuit_id: str, policy, grip: float):
    """Rows of a lap at a grip that the driver is not told about."""
    circuit = load_circuits()[circuit_id]
    with make_env(circuit) as env:
        options = flying_start(env, circuit.start_m)
        env.road = replace(env.road, grip=env.road.grip * grip)
        before = None
        for row in drive(env, policy, options):
            # The simulator sets the wing for a whole step from where the step starts.
            row["drs"] = int(
                before is not None
                and not row["brake"]
                and bool(env.track.in_drs_zone(before["station_m"]))
            )
            before = row
            yield row


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this would let a second server take the same port unnoticed.
    allow_reuse_address = os.name != "nt"


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    timeout = 20  # A page that stops reading must not hold the simulator.

    def local(self) -> bool:
        """Refuse other sites that point their name or a request at this port."""
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
        origin = self.headers.get("Sec-Fetch-Site", "none")
        api = self.path.startswith("/api/")
        if host in HOSTS and (not api or origin in ("none", "same-origin")):
            return True
        self.send_error(403)
        return False

    def do_HEAD(self):
        if self.local():
            super().do_HEAD()

    def list_directory(self, path):
        self.send_error(404)

    def do_GET(self):
        if not self.local():
            return
        url = urlsplit(self.path)
        if url.path == "/api/options":
            self.options()
        elif url.path == "/api/live":
            self.live({k: v[0] for k, v in parse_qs(url.query).items()})
        else:
            super().do_GET()

    def options(self):
        body = json.dumps(
            {
                "circuits": {
                    circuit: [{"id": d.id, "name": d.name} for d in drivers]
                    for circuit, drivers in available().items()
                },
                "grips": GRIPS,
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def event(self, name: str, data) -> None:
        text = json.dumps(data, allow_nan=False)
        self.wfile.write(f"event: {name}\ndata: {text}\n\n".encode())
        self.wfile.flush()

    def live(self, query: dict):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            circuit, driver = query.get("circuit"), query.get("driver")
            if driver not in [d.id for d in available().get(circuit, ())]:
                self.event("refused", "This driver is not available on this circuit.")
            elif query.get("grip", "1.0") not in map(str, GRIPS + (1,)):
                self.event("refused", "This road is not available.")
            elif not running.acquire(timeout=RELOAD_S):
                self.event("refused", "Another simulation is running.")
            else:
                try:
                    self.simulate(circuit, driver, float(query.get("grip", 1)))
                finally:
                    running.release()
        except (ConnectionError, TimeoutError):
            pass  # The page was closed or stopped the lap.

    def policy(self, circuit: str, driver: str):
        """Wait for the driver, noticing when the page is closed meanwhile."""
        future = preparing(circuit, driver)
        while not wait([future], WAIT_S).done:
            self.wfile.write(b": preparing\n\n")
            self.wfile.flush()
        try:
            return future.result()
        except Exception:
            preparing.cache_clear()  # Try again next time.
            raise

    def simulate(self, circuit: str, driver: str, grip: float):
        self.event("header", COLUMNS)
        started = None
        try:
            policy = self.policy(circuit, driver)
            with closing(live_rows(circuit, policy, grip)) as rows:
                for step, row in enumerate(rows):
                    now = time.perf_counter()
                    started = now if started is None else started
                    time.sleep(max(0.0, started + step * CONTROL_DT_S - now))
                    values = (row[k] for k in COLUMNS)
                    self.event("row", ["" if v is None else str(v) for v in values])
        except (ConnectionError, TimeoutError):
            raise
        except Exception:
            logging.getLogger(__name__).exception("The live lap failed")
            self.event("refused", "The simulation failed. The server window says why.")
            return
        self.event("end", {"outcome": row["outcome"]})

    def log_message(self, *args):
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--root", type=Path, default=ROOT / "viewer/dist")
    args = parser.parse_args()
    if not (args.root / "index.html").is_file():
        print("The viewer is not built. Only /api answers until npm run build.")
    try:
        server = Server(
            ("127.0.0.1", args.port), partial(Handler, directory=str(args.root))
        )
    except OSError as error:
        parser.exit(1, f"Port {args.port} cannot be used: {error}\n")
    print(f"Open http://127.0.0.1:{args.port}", flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
