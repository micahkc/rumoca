#!/usr/bin/env python3
"""Energy balance channel (SPEC_0056) across the annotated models.

    python3 examples/benchmarks/energy/run_energy_balance.py

Runs every `EnergyBench.Balanced.*` model, the annotated rotational chain, and
the annotated MSL examples under DP5, BDF, and implicit midpoint, and records
the largest `|energy_residual|` relative to the initial stored energy (and
absolute, for circuits that start empty). Writes `balance.csv` and
`plots/energy_residual_*.png` under `target/energy-bench/`.
"""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

# (file, model, horizon, midpoint step, needs MSL)
CASES = [
    ("EnergyBench.mo", "EnergyBench.Balanced.Pendulum", 21.39, 0.01, False),
    ("EnergyBench.mo", "EnergyBench.Balanced.DampedPendulum", 21.39, 0.01, False),
    ("EnergyBench.mo", "EnergyBench.Balanced.StopPendulum", 21.39, 0.01, False),
    ("EnergyBench.mo", "EnergyBench.Balanced.LCLadder", 420.4, 0.05, False),
    ("EnergyBench.mo", "EnergyBench.Balanced.DampedLCLadder", 420.4, 0.05, False),
    ("EnergyBench.mo", "EnergyBench.Balanced.Kepler", 62.83, 0.005, False),
    ("EnergyBench.mo", "EnergyBench.Balanced.LCLadderKCL", 120.0, 0.05, False),
    ("EnergyBench.mo", "EnergyBench.Balanced.LCLadderKCLBug", 120.0, 0.05, False),
    ("RotationalChain.mo", "RotationalChainBalanced", 220.7, 0.05, True),
    ("MslEnergyBalance.mo", "MslEnergyBalance.CauerLowPassAnalog", 60.0, 0.01, True),
    ("MslEnergyBalance.mo", "MslEnergyBalance.SeriesResonance", 1.0, 1e-4, True),
    ("MslEnergyBalance.mo", "MslEnergyBalance.ChuaCircuit", 5000.0, 0.05, True),
]
SOLVERS = {
    "dp5": ["--solver", "rk-like"],
    "bdf": ["--solver", "bdf"],
    "midpoint": ["--solver", "implicit-midpoint"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--rumoca", default=str(REPO / "target/release/rumoca"))
    p.add_argument(
        "--msl",
        default=os.environ.get("RUMOCA_MSL", str(REPO / "target/msl/ModelicaStandardLibrary-4.1.0")),
    )
    p.add_argument("--out", default=str(REPO / "target/energy-bench"))
    p.add_argument("--tol", type=float, default=1e-8, help="rtol (atol = tol / 100) for all runs")
    return p.parse_args()


def run(args, file: str, model: str, horizon: float, step: float, needs_msl: bool, solver: str, csv_path: Path):
    dt = horizon / 2000
    cmd = [args.rumoca, "sim", str(HERE / "models" / file), "--model", model, *SOLVERS[solver]]
    if solver == "midpoint":
        # Sample on the step grid: off-grid samples are interpolated.
        dt = step * max(1, round(dt / step))
        cmd += ["--fixed-step", repr(step)]
    cmd += [
        "--t-end", repr(horizon), "--dt", repr(dt),
        "--rtol", repr(args.tol), "--atol", repr(args.tol / 100), "--output", str(csv_path),
    ]
    if needs_msl:
        # The MSL distribution directory: it holds Modelica and ModelicaServices.
        cmd += ["--source-root", str(Path(args.msl).resolve())]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        return None, (proc.stderr.strip().splitlines() or ["?"])[-1]
    data = np.genfromtxt(csv_path, delimiter=",", names=True)
    return data, ""


def main() -> None:
    args = parse_args()
    out = Path(args.out)
    (out / "plots").mkdir(parents=True, exist_ok=True)
    scratch = out / "balance-traj"
    scratch.mkdir(exist_ok=True)
    rows = []
    series = {}
    for file, model, horizon, step, needs_msl in CASES:
        for solver in SOLVERS:
            path = scratch / f"{model}_{solver}.csv"
            data, error = run(args, file, model, horizon, step, needs_msl, solver, path)
            row = {"model": model, "solver": solver, "horizon": horizon, "status": "ok" if data is not None else f"failed: {error}"}
            if data is not None:
                residual = np.abs(data["energy_residual"])
                h0 = abs(float(data["energy_ledger"][0]))
                stored_scale = float(np.max(np.abs(data["energy_ledger"])))
                row.update(
                    max_abs=float(residual.max()),
                    h0=h0,
                    rel_h0=float(residual.max() / h0) if h0 > 0 else "",
                    rel_peak=float(residual.max() / stored_scale) if stored_scale > 0 else "",
                )
                series[(model, solver)] = (data["time"], data["energy_residual"])
                path.unlink()
            rows.append(row)
            print(f"{model:44s} {solver:9s} {row['status'][:60]:10s} max|r|={row.get('max_abs', float('nan')):.3e} rel_peak={row.get('rel_peak', '')}", flush=True)
    fields = ["model", "solver", "horizon", "status", "max_abs", "h0", "rel_h0", "rel_peak"]
    with (out / "balance.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    plot(series, out / "plots")
    print(f"wrote {out / 'balance.csv'}")


def plot(series, plots: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = list(dict.fromkeys(model for model, _ in series))
    fig, axes = plt.subplots(len(models), 1, figsize=(9, 2.1 * len(models)), squeeze=False)
    colors = {"dp5": "tab:blue", "bdf": "tab:orange", "midpoint": "tab:green"}
    for ax, model in zip(axes[:, 0], models):
        for solver, color in colors.items():
            if (model, solver) in series:
                t, r = series[(model, solver)]
                ax.semilogy(t, np.abs(r) + 1e-18, color=color, lw=0.8, label=solver)
        ax.set_title(model, fontsize=9)
        ax.set_ylabel("|residual|")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=7)
    axes[-1, 0].set_xlabel("t")
    fig.tight_layout()
    fig.savefig(plots / "energy_residual_all.png", dpi=100)
    plt.close(fig)


if __name__ == "__main__":
    main()
