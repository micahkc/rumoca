#!/usr/bin/env python3
"""Print the results-note tables from a benchmark summary.csv as Markdown."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def fmt(value: str, spec: str) -> str:
    return format(float(value), spec) if value not in ("", None) else "—"


def setting(row: dict) -> str:
    if row.get("steps_per_period"):
        return f"{row['steps_per_period']}/period"
    return f"{float(row['tol']):.0e}"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("summary", nargs="?", default=str(REPO / "target/energy-bench/summary.csv"))
    args = p.parse_args()
    rows = list(csv.DictReader(open(args.summary)))
    models = list(dict.fromkeys(r["model"] for r in rows))
    solvers = list(dict.fromkeys(r["solver"] for r in rows))
    for horizon in ("short", "long"):
        print(f"\n### {horizon} horizon\n")
        print("| model | solver | tol or steps | status | wall [s] | steps | RHS | JVP | Newton setups | state err | energy drift | energy err vs ref |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for model in models:
            for solver in solvers:
                for r in rows:
                    if (r["model"], r["solver"], r["horizon"]) != (model, solver, horizon):
                        continue
                    print(
                        f"| {model} | {solver} | {setting(r)} | {r['status']} | "
                        f"{fmt(r['hot_seconds'], '.4g')} | {r['steps'] or '—'} | {r['rhs_evals'] or '—'} | "
                        f"{r['jvp_evals'] or '—'} | {r['newton_setups'] or '—'} | "
                        f"{fmt(r['state_err'], '.2e')} | {fmt(r['energy_drift'], '.2e')} | "
                        f"{fmt(r['energy_err'], '.2e')} |"
                    )

    print("\n### Cheapest run reaching a target state error (long horizon)\n")
    print("| model | target | dp5 wall [s] (tol) | bdf wall [s] (tol) |")
    print("|---|---|---|---|")
    for model in models:
        for target in (1e-2, 1e-4, 1e-6):
            cells = []
            for solver in ("dp5", "bdf"):
                ok = [
                    r
                    for r in rows
                    if r["model"] == model
                    and r["solver"] == solver
                    and r["horizon"] == "long"
                    and r["status"] == "ok"
                    and float(r["state_err"]) <= target
                ]
                best = min(ok, key=lambda r: float(r["hot_seconds"]), default=None)
                cells.append(
                    f"{float(best['hot_seconds']):.3g} ({float(best['tol']):.0e})" if best else "not reached"
                )
            print(f"| {model} | {target:.0e} | {cells[0]} | {cells[1]} |")


if __name__ == "__main__":
    main()
