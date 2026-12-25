"""The circuit registry and the local simulation server."""

import json
import socket
from http.client import HTTPConnection
from threading import Event, Thread

import pytest

from formularl.circuits import Driver, load_circuit, load_circuits, load_drivers
from scripts import export_viewer, live_server


def test_registry_lists_complete_circuits_and_drivers():
    circuits = load_circuits()
    assert {"spa", "silverstone"} <= circuits.keys()
    assert all(
        c.geometry.is_absolute() and c.plan.is_absolute() for c in circuits.values()
    )
    drivers = load_drivers()
    assert {"learned", "learned-seven", "numerical", "adaptive"} <= drivers.keys()
    assert drivers["learned-spa"].drives(circuits["spa"])
    assert not drivers["learned-spa"].drives(circuits["silverstone"])
    # A policy keeps the plan that its observations describe.
    spa = circuits["spa"]
    assert drivers["adaptive"].plan(spa) == spa.fast_plan != spa.plan
    assert drivers["learned-adaptive"].plan(spa) == spa.plan
    with pytest.raises(ValueError, match="Unknown circuit"):
        load_circuit("nowhere")


def test_viewer_shows_recorded_laps_then_listed_ones(monkeypatch, tmp_path):
    circuit = load_circuit("spa")
    monkeypatch.setattr(type(circuit), "recorded", tmp_path)
    extra = tmp_path / "extra.csv"
    for lap in (extra, tmp_path / "learned/lap.csv", tmp_path / "numerical/lap.csv"):
        lap.parent.mkdir(exist_ok=True)
        lap.touch()
    circuit.laps[:] = [
        {"driver": "Extra", "replay": str(extra)},
        {"driver": "Missing", "replay": str(tmp_path / "missing.csv")},
    ]
    names = [lap["driver"] for lap in export_viewer.laps_of(circuit)]
    drivers = load_drivers()
    assert names == [drivers["learned"].name, drivers["numerical"].name, "Extra"]


@pytest.fixture
def server(monkeypatch, tmp_path):
    def rows(circuit, policy, grip):
        assert policy != "broken"
        for step in range(3):
            row = dict.fromkeys(live_server.COLUMNS) | {"elapsed_s": 0.05 * step}
            yield row | {"outcome": "lap_complete" if step == 2 else None}

    monkeypatch.setattr(live_server, "live_rows", rows)
    monkeypatch.setattr(live_server, "WAIT_S", 0.02)
    monkeypatch.setattr(live_server, "RELOAD_S", 2.0)
    monkeypatch.setattr(live_server, "prepare", lambda circuit, driver: driver)
    drivers = [Driver(name, name) for name in ("numerical", "broken", "slow")]
    monkeypatch.setattr(live_server, "available", lambda: {"spa": drivers})
    live_server.preparing.cache_clear()
    server = live_server.Server(
        ("127.0.0.1", 0),
        live_server.partial(live_server.Handler, directory=str(tmp_path)),
    )
    Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()
    live_server.preparing.cache_clear()


@pytest.fixture
def ask(server):
    def get(path, method="GET", **headers):
        connection = HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        connection.request(method, path, headers=headers)
        response = connection.getresponse()
        return response.status, response.read().decode()

    return get


def test_live_lap_streams_a_header_rows_and_the_outcome(ask):
    status, body = ask("/api/live?circuit=spa&driver=numerical&grip=0.94")
    events = [part.split("\n") for part in body.strip().split("\n\n")]
    assert status == 200
    assert [e[0].removeprefix("event: ") for e in events] == [
        "header",
        *["row"] * 3,
        "end",
    ]
    header, row = (json.loads(e[1].removeprefix("data: ")) for e in events[:2])
    assert len(header) == len(row)


@pytest.mark.parametrize(
    "query",
    [
        "circuit=../x&driver=numerical",
        "circuit=spa&driver=x",
        "circuit=spa&driver=numerical&grip=nan",
    ],
)
def test_live_server_refuses_unknown_requests(ask, query):
    assert "event: refused" in ask(f"/api/live?{query}")[1]


def test_live_server_refuses_other_sites(ask):
    assert ask("/api/options", Host="evil.example")[0] == 403
    assert ask("/index.html", "HEAD", Host="evil.example")[0] == 403
    for origin in ("cross-site", "same-site"):
        assert ask("/api/options", **{"Sec-Fetch-Site": origin})[0] == 403
    assert ask("/")[0] == 404  # No listing of a folder without a page.


def test_live_server_reports_a_failed_simulation_and_goes_on(ask):
    assert "event: refused" in ask("/api/live?circuit=spa&driver=broken")[1]
    assert "event: end" in ask("/api/live?circuit=spa&driver=numerical")[1]


def test_closed_page_frees_the_simulator_while_a_driver_is_prepared(
    ask, server, monkeypatch
):
    go = Event()
    monkeypatch.setattr(
        live_server, "prepare", lambda _, driver: driver != "slow" or go.wait(10)
    )
    try:
        with socket.create_connection(("127.0.0.1", server.server_port)) as page:
            page.sendall(
                b"GET /api/live?circuit=spa&driver=slow HTTP/1.0\r\n"
                b"Host: 127.0.0.1\r\n\r\n"
            )
            while b": preparing" not in page.recv(4096):
                pass
            assert live_server.running.locked()
        assert "event: end" in ask("/api/live?circuit=spa&driver=numerical")[1]
        assert not go.is_set()
    finally:
        go.set()


def test_live_server_does_not_share_its_port(server, tmp_path):
    with pytest.raises(OSError):
        live_server.Server(server.server_address, live_server.Handler)
