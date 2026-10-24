#!/usr/bin/env python3
"""Energy-structure baseline: DP5 and BDF across tolerances on small models.

One command regenerates every CSV and plot:

    python3 examples/benchmarks/energy/run_energy_bench.py

Each run goes through `rumoca sim bench --batch`, which compiles and prepares
the model once and then times hot runs of the same prepared component, so the
wall clock is integration plus the common host, not compilation. The bench
reports step, derivative-evaluation, Jacobian-vector-product and Newton-matrix
counts of the last timed run and writes its trajectory, from which this script
computes state error against an independent reference (references.py) and the
stored-energy error.

Outputs (default `target/energy-bench/`):
  summary.csv             one row per (model, horizon, solver, tolerance)
  energy/<run>.csv        t, H(t) - H(0), H_ref(t) - H(0) for every run
  plots/error_vs_wall_<model>.png
  plots/energy_drift_<model>.png
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from references import MODELS, Model  # noqa: E402

REPO = HERE.parents[2]
TOLERANCES = [10.0**-k for k in range(3, 11)]
HORIZONS = {"short": 10, "long": 10_000}
# Adaptive solvers sweep tolerance; fixed-step solvers sweep steps per period
# with their Newton tolerance held at FIXED_STEP_NEWTON_TOL.
ADAPTIVE_SOLVERS = {"dp5": "rk-like", "bdf": "bdf"}
FIXED_SOLVERS = {"midpoint": "implicit-midpoint", "rk4": "fixed-rk4"}
STEPS_PER_PERIOD = [2**k for k in range(4, 13)]
FIXED_STEP_NEWTON_TOL = 1e-10
OUTPUT_POINTS = 2000

SUMMARY_FIELDS = [
    "model",
    "horizon",
    "periods",
    "t_end",
    "solver",
    "tol",
    "steps_per_period",
    "status",
    "hot_seconds",
    "steps",
    "roots",
    "rhs_evals",
    "jvp_evals",
    "newton_setups",
    "state_err",
    "energy_drift",
    "energy_err",
    "compile_seconds",
    "prepare_seconds",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--rumoca", default=str(REPO / "target/release/rumoca"))
    p.add_argument(
        "--msl",
        default=os.environ.get("RUMOCA_MSL", str(REPO / "target/msl/ModelicaStandardLibrary-4.1.0")),
        help="directory containing 'Modelica 4.1.0' (for the rotational chain)",
    )
    p.add_argument("--out", default=str(REPO / "target/energy-bench"))
    p.add_argument("--models", nargs="*", default=list(MODELS))
    p.add_argument("--horizons", nargs="*", default=list(HORIZONS))
    p.add_argument("--solvers", nargs="*", default=[*ADAPTIVE_SOLVERS, *FIXED_SOLVERS])
    p.add_argument("--tolerances", nargs="*", type=float, default=TOLERANCES)
    p.add_argument("--steps-per-period", nargs="*", type=int, default=STEPS_PER_PERIOD)
    p.add_argument(
        "--max-wall",
        type=float,
        default=60.0,
        help="wall-clock budget per run; tighter tolerances are skipped after a timeout",
    )
    p.add_argument("--plots-only", action="store_true", help="redraw plots from summary.csv")
    p.add_argument(
        "--rerun", action="store_true", help="ignore runs saved in <out>/rows/ and run them again"
    )
    return p.parse_args()


def msl_root(path: str) -> str:
    root = Path(path)
    candidate = root / "Modelica 4.1.0"
    if not candidate.is_dir():
        raise SystemExit(f"MSL not found at {candidate}; pass --msl or set RUMOCA_MSL")
    return str(candidate)


def settings(args, solver: str) -> list[tuple[str, dict]]:
    """A solver's sweep, coarse to fine: `(tag, setting)` pairs."""
    if solver in FIXED_SOLVERS:
        return [(f"n{n}", {"steps_per_period": n}) for n in sorted(args.steps_per_period)]
    return [(f"{tol:.0e}", {"tol": tol}) for tol in sorted(args.tolerances, reverse=True)]


def output_interval(model: Model, t_end: float, setting: dict) -> float:
    """About OUTPUT_POINTS samples; for a fixed step, a whole number of steps,
    so every sample is a step endpoint rather than an interpolated value."""
    if "steps_per_period" not in setting:
        return t_end / OUTPUT_POINTS
    step = model.period / setting["steps_per_period"]
    return step * max(1, round(t_end / OUTPUT_POINTS / step))


def bench_command(args, model: Model, solver: str, setting: dict, t_end: float, traj: Path):
    if solver in FIXED_SOLVERS:
        step = model.period / setting["steps_per_period"]
        method = [FIXED_SOLVERS[solver], "--fixed-step", repr(step)]
        tol = FIXED_STEP_NEWTON_TOL
    else:
        method = [ADAPTIVE_SOLVERS[solver]]
        tol = setting["tol"]
    cmd = [
        args.rumoca,
        "sim",
        "bench",
        str(HERE / "models" / model.file),
        "--model",
        model.name,
        "--solver",
        *method,
        "--batch",
        "--rtol",
        repr(tol),
        "--atol",
        repr(tol),
        "--t-end",
        repr(t_end),
        "--dt",
        repr(output_interval(model, t_end, setting)),
        "--max-wall-seconds",
        repr(args.max_wall),
        "--trajectory",
        str(traj),
        "--json",
    ]
    if model.needs_msl:
        cmd += ["--source-root", msl_root(args.msl)]
    return cmd


def run_bench(cmd: list[str], budget: float) -> tuple[dict | None, str]:
    """Run once untimed-warm and once timed when the run is cheap; a run near
    the budget is timed once with no warm-up."""
    quick = cmd + ["--iterations", "1", "--warmups", "0"]
    try:
        proc = subprocess.run(quick, capture_output=True, text=True, timeout=budget * 3 + 120)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        reason = " | ".join(tail)
        timed_out = "timeout after" in reason or "wall" in reason.lower()
        return None, "timeout" if timed_out else f"failed: {reason}"
    report = json.loads(proc.stdout)
    if report["hot_best_seconds"] < 0.5:
        proc = subprocess.run(
            cmd + ["--iterations", "5", "--warmups", "1"], capture_output=True, text=True
        )
        if proc.returncode == 0:
            report = json.loads(proc.stdout)
    return report, "ok"


def read_trajectory(
    path: Path, states: tuple[str, ...], dt: float
) -> tuple[np.ndarray, np.ndarray]:
    with path.open() as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = np.array([[float(v) for v in row] for row in reader])
    index = {name: i for i, name in enumerate(header)}
    missing = [s for s in states if s not in index]
    if missing:
        raise SystemExit(f"{path}: trajectory lacks columns {missing}; has {header[:12]}...")
    t = rows[:, index["time"]]
    x = rows[:, [index[s] for s in states]]
    # Compare on the output grid only. Rows off the grid are event left/right
    # limits; a reference whose event time differs from the run's by roundoff
    # sits on the other side of the jump there, so grid points that close to an
    # event are dropped too.
    on_grid = np.abs(t / dt - np.round(t / dt)) < 1e-9 * np.maximum(1.0, t / dt)
    # Nearest event per row by binary search: O(n log m) memory-flat. A dense
    # rows-by-events distance matrix is several GB on the long event horizon.
    events = np.sort(t[~on_grid])
    near_event = np.zeros_like(on_grid)
    if events.size:
        right = np.clip(np.searchsorted(events, t), 0, events.size - 1)
        left = np.clip(right - 1, 0, events.size - 1)
        gap = np.minimum(np.abs(t - events[left]), np.abs(t - events[right]))
        near_event = gap < 1e-6 * max(1.0, float(t[-1]))
    keep = on_grid & ~near_event & np.append(np.diff(t) > 0.0, True)
    return t[keep], x[keep]


def measure(model: Model, t: np.ndarray, x: np.ndarray) -> dict:
    ref = model.reference(t)
    scale = np.max(np.abs(ref))
    state_err = float(np.max(np.abs(x - ref)) / scale)
    h = model.energy(x)
    h_ref = model.energy(ref)
    # Every run starts at t = 0, so the reference's first sample is the exact
    # initial state.
    assert t[0] == 0.0, t[0]
    h0 = float(h_ref[0])
    return {
        "state_err": state_err,
        "energy_drift": float(np.max(np.abs(h - h0)) / abs(h0)),
        "energy_err": float(np.max(np.abs(h - h_ref)) / abs(h0)),
        "series": np.column_stack([t, (h - h0) / abs(h0), (h_ref - h0) / abs(h0)]),
    }


def run_all(args) -> list[dict]:
    out = Path(args.out)
    (out / "traj").mkdir(parents=True, exist_ok=True)
    (out / "energy").mkdir(parents=True, exist_ok=True)
    (out / "rows").mkdir(parents=True, exist_ok=True)
    rows = []
    for key in args.models:
        model = MODELS[key]
        for horizon in args.horizons:
            periods = HORIZONS[horizon]
            t_end = periods * model.period
            for solver in args.solvers:
                timed_out = False
                for label, setting in settings(args, solver):
                    row = {
                        "model": key,
                        "horizon": horizon,
                        "periods": periods,
                        "t_end": t_end,
                        "solver": solver,
                        **setting,
                    }
                    if timed_out:
                        row["status"] = "skipped"
                        rows.append(row)
                        continue
                    tag = f"{key}_{horizon}_{solver}_{label}"
                    saved = out / "rows" / f"{tag}.json"
                    if saved.exists() and not args.rerun:
                        row = json.loads(saved.read_text())
                        timed_out = row["status"] == "timeout"
                        rows.append(row)
                        continue
                    traj = out / "traj" / f"{tag}.csv"
                    started = time.time()
                    report, status = run_bench(
                        bench_command(args, model, solver, setting, t_end, traj), args.max_wall
                    )
                    row["status"] = status
                    if report is not None:
                        counts = report["last_run_counts"]
                        row.update(
                            hot_seconds=report["hot_best_seconds"],
                            steps=counts["solver_steps"],
                            roots=counts["root_hits"],
                            rhs_evals=counts["derivative_evaluations"],
                            jvp_evals=counts["jacobian_vector_products"],
                            newton_setups=counts["newton_matrix_setups"],
                            compile_seconds=report["compile_seconds"],
                            prepare_seconds=report["prepare_seconds"],
                        )
                        t, x = read_trajectory(
                            traj, model.states, output_interval(model, t_end, setting)
                        )
                        metrics = measure(model, t, x)
                        np.savetxt(
                            out / "energy" / f"{tag}.csv",
                            metrics.pop("series"),
                            delimiter=",",
                            header="t,dH_rel,dH_ref_rel",
                            comments="",
                        )
                        row.update(metrics)
                        traj.unlink()
                    else:
                        timed_out = status == "timeout"
                    saved.write_text(json.dumps(row))
                    rows.append(row)
                    print(
                        f"{tag:42s} {status:8s} {row.get('hot_seconds', float('nan')):9.4f}s "
                        f"steps={row.get('steps', '-')} err={row.get('state_err', float('nan')):.2e} "
                        f"dH={row.get('energy_drift', float('nan')):.2e} "
                        f"({time.time() - started:.1f}s)",
                        flush=True,
                    )
    return rows


def write_summary(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in SUMMARY_FIELDS})


def read_summary(path: Path) -> list[dict]:
    with path.open() as fh:
        return list(csv.DictReader(fh))


def plot(rows: list[dict], out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    ok = [r for r in rows if r["status"] == "ok"]
    styles = {
        "dp5": ("tab:blue", "o"),
        "bdf": ("tab:orange", "s"),
        "midpoint": ("tab:green", "^"),
        "rk4": ("tab:red", "v"),
    }
    for key in sorted({r["model"] for r in ok}):
        fig, axes = plt.subplots(2, 2, figsize=(11, 8), squeeze=False)
        for col, horizon in enumerate(HORIZONS):
            for solver in styles:
                pts = [r for r in ok if r["model"] == key and r["horizon"] == horizon and r["solver"] == solver]
                if not pts:
                    continue
                color, marker = styles[solver]
                wall = [float(r["hot_seconds"]) for r in pts]
                for row_i, metric in enumerate(["state_err", "energy_drift"]):
                    axes[row_i][col].loglog(
                        wall, [float(r[metric]) for r in pts], marker=marker, color=color, label=solver
                    )
            axes[0][col].set_title(f"{key}, {horizon} horizon ({HORIZONS[horizon]} periods)")
            axes[0][col].set_ylabel("max state error (relative)")
            axes[1][col].set_ylabel("max |H(t) - H(0)| / H(0)")
            for row_i in range(2):
                axes[row_i][col].set_xlabel("hot wall clock [s]")
                axes[row_i][col].grid(True, which="both", alpha=0.3)
                axes[row_i][col].legend()
        fig.tight_layout()
        fig.savefig(plots / f"error_vs_wall_{key}.png", dpi=110)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 4), squeeze=False)
        panels = [("tol 1e-6, 64 steps/period", "1e-06", "n64"), ("tol 1e-9, 512 steps/period", "1e-09", "n512")]
        for col, (title, tol_tag, step_tag) in enumerate(panels):
            ax = axes[0][col]
            for solver in styles:
                label = step_tag if solver in FIXED_SOLVERS else tol_tag
                path = out / "energy" / f"{key}_long_{solver}_{label}.csv"
                if not path.exists():
                    continue
                data = np.loadtxt(path, delimiter=",", skiprows=1)
                color, _ = styles[solver]
                ax.semilogy(data[1:, 0], np.abs(data[1:, 1]) + 1e-17, color=color, label=solver, lw=0.8)
            ax.set_title(f"{key}: energy drift, long horizon, {title}", fontsize=9)
            ax.set_xlabel("t")
            ax.set_ylabel("|H(t) - H(0)| / H(0)")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(plots / f"energy_drift_{key}.png", dpi=110)
        plt.close(fig)


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = out / "summary.csv"
    if args.plots_only:
        rows = read_summary(summary)
    else:
        if not Path(args.rumoca).exists():
            raise SystemExit(f"{args.rumoca} missing: cargo build --release -p rumoca")
        rows = run_all(args)
        write_summary(rows, summary)
        rows = read_summary(summary)
    plot(rows, out)
    print(f"wrote {summary} and {out / 'plots'}")


if __name__ == "__main__":
    main()
