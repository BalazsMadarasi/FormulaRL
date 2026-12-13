"""Plot and replay recorded public-environment Spa laps."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from formularl.spa_track import DEFAULT_SPA_GEOMETRY, SpaTrack
from scripts.validate_spa_simulation import OUTPUT as VALIDATION

matplotlib.use("Agg")
from matplotlib import pyplot as plt

EVIDENCE_COLORS = {
    "paint": ("#236db1", "September paint"),
    "interpolation": ("#598b77", "Interpolated gap"),
    "nominal_transition": ("#aa8354", "Nominal transition"),
    "nominal": ("#838a94", "Nominal width"),
}
CONFLICT = ("#bc533b", "Registration dispute")


def _lap_figure(trace: pd.DataFrame, output: Path) -> None:
    channels_by_axis = (
        (("speed_mps", "Actual", 3.6), ("target_speed_mps", "Target", 3.6)),
        (("throttle", "Throttle", 1), ("brake", "Brake", 1)),
        (
            ("steering_rad", "Road wheel", 180 / np.pi),
            ("steering_request_rad", "Requested", 180 / np.pi),
        ),
        (("front_normal_n", "Front", 0.001), ("rear_normal_n", "Rear", 0.001)),
        (("front_utilization", "Front peak", 1), ("rear_utilization", "Rear peak", 1)),
        (
            ("left_clearance_m", "Left", 1),
            ("right_clearance_m", "Right", 1),
            ("minimum_substep_clearance_m", "Minimum substep", 1),
        ),
    )
    labels = (
        "Speed (km/h)",
        "Pedal request",
        "Steering (deg)",
        "Axle load (kN)",
        "Tyre utilization",
        "CG clearance (m)",
    )
    figure, axes = plt.subplots(
        6, 1, figsize=(13, 11), sharex=True, layout="constrained"
    )
    station = trace["progress_m"]
    colors = ("#286aa3", "#ba5738", "#688778")
    for axis, channels, label in zip(axes, channels_by_axis, labels, strict=True):
        for color, (column, title, scale) in zip(colors, channels):
            axis.plot(station, trace[column] * scale, label=title, color=color, lw=0.95)
        axis.set(ylabel=label)
        axis.legend(loc="upper right", fontsize=8, ncol=len(channels))
        axis.grid(alpha=0.2)
    if station.iloc[-1] > 0:
        axes[-1].set_xlim(0, station.iloc[-1])
    axes[-1].set(xlabel="Net simulation progress (horizontal metres)")
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _route_figure(
    track: SpaTrack, trace: pd.DataFrame, summary: dict, directory: Path, output: Path
) -> None:
    figure, (route, sections) = plt.subplots(
        1, 2, figsize=(13, 6), layout="constrained"
    )
    stations = np.linspace(0, track.length_m, 3001)
    frames = [track.frame(s) for s in stations]
    center = np.array([(frame.x_m, frame.y_m) for frame in frames])
    for edge in ("left_boundary_xy", "right_boundary_xy"):
        border = np.array([getattr(frame, edge) for frame in frames])
        route.plot(*border.T, color="#81909c", lw=0.6)
    route.plot(trace.x_m, trace.y_m, lw=1.0, color="#236db1", label="Recorded drive")
    route.scatter(
        trace.x_m.iloc[0], trace.y_m.iloc[0], color="#598b77", s=18, label="Spawn"
    )
    route.set_title("Default lap")
    route.legend(fontsize=8, loc="best")
    sections.plot(*center.T, color="#b2b9c3", lw=1.1)
    for run in summary["episodes"]:
        passed = run["outcome"] in {"section_complete", "lap_complete"}
        if passed and not run["case"].startswith("section-"):
            continue
        attempt = pd.read_csv(directory / run["trajectory"])
        color = None if passed else CONFLICT[0]
        label = run["case"].removeprefix("section-").replace("-", " ").capitalize()
        sections.plot(attempt.x_m, attempt.y_m, lw=2, color=color, label=label)
        if not passed:
            sections.scatter(
                attempt.x_m.iloc[-1], attempt.y_m.iloc[-1], color=color, marker="x"
            )
    if sections.get_legend_handles_labels()[0]:
        sections.legend(fontsize=8, loc="best")
    sections.set_title("Diagnostic sections")
    for axis in (route, sections):
        axis.set(aspect="equal", xlabel="Local X (m)", ylabel="Local Y (m)")
    figure.savefig(output, dpi=150)
    plt.close(figure)


def _replay(track: SpaTrack, trace: pd.DataFrame, output: Path) -> None:
    import plotly.graph_objects as go
    from plotly.io import to_html

    stations = np.linspace(0, track.length_m, int(np.ceil(track.length_m / 2.5)) + 1)
    frames = [track.frame(s) for s in stations]
    left = [track.surface(s, f.left_limit_m).position for s, f in zip(stations, frames)]
    right = [
        track.surface(s, f.right_limit_m).position for s, f in zip(stations, frames)
    ]
    vertices = np.array(left + right)
    count = len(left)
    i = np.arange(count - 1)
    evidence = [track.evidence(s) for s in (stations[:-1] + stations[1:]) / 2]
    colors = [
        CONFLICT[0]
        if entry.boundary_conflict
        else EVIDENCE_COLORS[entry.boundary_source][0]
        for entry in evidence
    ]
    figure = go.Figure(
        go.Mesh3d(
            x=vertices[:, 0],
            y=vertices[:, 1],
            z=vertices[:, 2],
            i=np.r_[i, i + 1],
            j=np.r_[i + 1, count + i + 1],
            k=np.r_[count + i, count + i],
            facecolor=colors * 2,
            hoverinfo="skip",
            name="Provisional road",
        )
    )
    for color, label in (*EVIDENCE_COLORS.values(), CONFLICT):
        figure.add_scatter3d(
            x=[None],
            y=[None],
            z=[None],
            mode="lines",
            name=label,
            line={"color": color, "width": 6},
            hoverinfo="skip",
            showlegend=True,
        )
    for boundary in (vertices[:count], vertices[count:]):
        figure.add_scatter3d(
            x=boundary[:, 0],
            y=boundary[:, 1],
            z=boundary[:, 2],
            mode="lines",
            line={"color": "#e0e6ea", "width": 2},
            showlegend=False,
            hoverinfo="skip",
        )
    figure.add_scatter3d(
        x=trace.x_m.to_numpy(),
        y=trace.y_m.to_numpy(),
        z=trace.z_m.to_numpy(),
        mode="lines",
        name="Recorded drive",
        line={"color": "#f0b54e", "width": 4},
        hoverinfo="skip",
    )
    marker = len(figure.data)
    figure.add_scatter3d(
        x=[trace.x_m.iloc[0]],
        y=[trace.y_m.iloc[0]],
        z=[trace.z_m.iloc[0]],
        mode="lines+markers",
        name="Car",
        showlegend=False,
        hoverinfo="skip",
        line={"color": "#e6faff", "width": 8},
        marker={"color": "#e6faff", "size": [5, 2]},
    )
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="#101722",
        hovermode=False,
        margin={"l": 0, "r": 0, "t": 0, "b": 0},
        uirevision="spa",
        legend={"x": 0.01, "y": 0.99, "bgcolor": "rgba(16,23,34,0.8)"},
        scene={
            "aspectmode": "data",
            "bgcolor": "#101722",
            "xaxis": {
                "title": "Local X (m)",
                "gridcolor": "#2c3b4e",
                "showbackground": False,
            },
            "yaxis": {
                "title": "Local Y (m)",
                "gridcolor": "#2c3b4e",
                "showbackground": False,
            },
            "zaxis": {
                "title": "Elevation (m)",
                "gridcolor": "#2c3b4e",
                "showbackground": False,
            },
            "camera": {"eye": {"x": 0.95, "y": -1.30, "z": 3.70}},
        },
    )
    columns = ["time_s", "speed_mps", "x_m", "y_m", "z_m"]
    columns += [
        f"{name}_{a}" for name in ("body_forward", "surface_normal") for a in "xyz"
    ]
    samples = trace[columns].to_numpy()
    if not np.isfinite(samples).all() or np.any(np.diff(samples[:, 0]) <= 0):
        raise ValueError(
            "A replay needs finite poses and strictly increasing recorded time."
        )
    data = json.dumps(samples.round(8).tolist(), separators=(",", ":"), allow_nan=False)
    javascript = """
const plot = document.getElementById("spa-track");
const slider = document.getElementById("timeline");
const toggle = document.getElementById("toggle");
const stats = document.getElementById("stats");
const times = RECORDS;
const end = times[times.length - 1][0];
slider.max = end;
let playing = false, startTime = 0, elapsed = 0, lastIndex = -1, animation;
function seek(time) {
    elapsed = Math.min(end, Math.max(0, time));
    slider.value = elapsed;
    let low = 0, high = times.length - 1;
    while (low < high) {
        const mid = Math.floor((low + high + 1) / 2);
        if (times[mid][0] <= elapsed) low = mid;
        else high = mid - 1;
    }
    if (low === lastIndex) return;
    lastIndex = low;
    const [t, speed, x, y, z, fx, fy, fz, nx, ny, nz] = times[low];
    stats.textContent = (speed * 3.6).toFixed(1) + " km/h, " + t.toFixed(2) + " / " + end.toFixed(2) + " s";
    const lift = 0.8, length = 11;
    const a = x + lift * nx, b = y + lift * ny, c = z + lift * nz;
    Plotly.restyle(plot, {x: [[a, a + length * fx]], y: [[b, b + length * fy]],
        z: [[c, c + length * fz]]}, [MARKER]);
}
function setPlaying(value) {
    playing = value;
    toggle.textContent = playing ? "Pause" : "Play";
    if (playing) {
        if (elapsed === end) seek(0);
        startTime = performance.now() - elapsed * 1000;
        animation = requestAnimationFrame(tick);
    } else {
        cancelAnimationFrame(animation);
    }
}
function tick(now) {
    if (!playing) return;
    seek((now - startTime) / 1000);
    if (elapsed < end) animation = requestAnimationFrame(tick);
    else setPlaying(false);
}
toggle.onclick = () => setPlaying(!playing);
slider.oninput = () => {
    seek(Number(slider.value));
    if (playing) startTime = performance.now() - elapsed * 1000;
};
seek(0);
"""
    plot = to_html(
        figure,
        full_html=False,
        include_plotlyjs=True,
        default_height="100%",
        div_id="spa-track",
        config={"displaylogo": False, "responsive": True},
        post_script=javascript.replace("RECORDS", data).replace("MARKER", str(marker)),
    )
    document = (
        """<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FormulaRL · Spa lap replay</title>
<style>
body { margin: 0; background: #101722; color: #eef4fa; font: 16px system-ui, sans-serif;
       height: 100dvh; display: grid; grid-template-rows: auto minmax(0, 1fr) }
header { display: flex; align-items: center; flex-wrap: wrap; gap: .85rem;
         padding: .8rem 1rem; border-bottom: 1px solid #293648 }
h1 { margin: 0; font-size: 1.1rem; font-weight: 640 }
button { background: #375878; color: white; border: 0; border-radius: .25rem;
         font: inherit; padding: .4rem .8rem; min-width: 5rem }
input { flex: 1; min-width: 8rem; accent-color: #efb655 }
output { min-width: 13rem; font-variant-numeric: tabular-nums }
main, main > div { height: 100%; min-height: 0 }
</style>
<header><h1>Provisional Spa lap</h1><button id="toggle" type="button">Play</button>
<input id="timeline" aria-label="Replay elapsed time" type="range" min="0" step="any" value="0">
<output id="stats"></output></header>
<main>"""
        + plot
        + "</main></html>"
    )
    output.write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--geometry", type=Path, default=DEFAULT_SPA_GEOMETRY)
    parser.add_argument("--input-dir", type=Path, default=VALIDATION)
    parser.add_argument("--case", default="default")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("outputs/spa_simulation/figures")
    )
    args = parser.parse_args()
    summary = json.loads((args.input_dir / "validation_summary.json").read_bytes())
    track = SpaTrack.load(
        args.geometry, historical_bank=summary["historical_bank_sensitivity"]
    )
    if summary["geometry_sha256"] != track.geometry_sha256:
        raise ValueError("Trajectory run and plotted geometry have different hashes.")
    run = next(row for row in summary["episodes"] if row["case"] == args.case)
    source = args.input_dir / run["trajectory"]
    if sha256(source.read_bytes()).hexdigest() != run["trajectory_sha256"]:
        raise ValueError("Trajectory checksum differs from the validation summary.")
    trace = pd.read_csv(source)
    args.output_dir.mkdir(exist_ok=True, parents=True)
    _lap_figure(trace, args.output_dir / "driving.png")
    _route_figure(
        track, trace, summary, args.input_dir, args.output_dir / "trajectories.png"
    )
    if run["outcome"] == "lap_complete" and run["all_recorded_transitions_valid"]:
        _replay(track, trace, args.output_dir / "spa_lap_replay.html")
    print(args.output_dir)


if __name__ == "__main__":
    main()
