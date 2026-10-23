"""Reference solutions and stored energies for the energy benchmark models.

Every reference is computed here, independently of Rumoca: closed forms where
they exist (pendulum by Jacobi elliptic functions, Kepler by Kepler's equation,
the linear ladder and chain by their modal decomposition) and a tight DOP853
integration otherwise (damped pendulum, pendulum with a hard stop).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import ellipj, ellipk

# The parameters below must match models/EnergyBench.mo and
# models/RotationalChain.mo.
G, LENGTH, MASS, THETA0 = 9.81, 1.0, 1.0, 1.0
PENDULUM_DAMPING = 0.01
THETA_STOP = -0.5
LADDER_SECTIONS = 10
LADDER_DAMPED_R = 0.002
KEPLER_E = 0.6
CHAIN_J, CHAIN_C, CHAIN_N = 1.0, 1.0, 5

REFERENCE_TOL = 1e-13


@dataclass(frozen=True)
class Model:
    """One benchmark model: where it lives, what its states are called, its
    nominal period, its stored energy, and its reference solution."""

    key: str
    file: str
    name: str
    states: tuple[str, ...]
    period: float
    conservative: bool
    has_event: bool
    energy: Callable[[np.ndarray], np.ndarray]
    reference: Callable[[np.ndarray], np.ndarray]
    needs_msl: bool = False


# --- pendulum ---------------------------------------------------------------

_W0 = math.sqrt(G / LENGTH)
_K = math.sin(THETA0 / 2.0)
_QUARTER = ellipk(_K * _K)
PENDULUM_PERIOD = 4.0 * _QUARTER / _W0


def pendulum_energy(x: np.ndarray) -> np.ndarray:
    theta, w = x[:, 0], x[:, 1]
    return 0.5 * MASS * LENGTH**2 * w**2 + MASS * G * LENGTH * (1.0 - np.cos(theta))


def pendulum_exact(t: np.ndarray) -> np.ndarray:
    # sin(theta/2) = k sn(K - w0 t | k^2), w = -2 k w0 cn(K - w0 t | k^2).
    # The argument is reduced modulo the real period 4K first so long horizons
    # keep the phase to roundoff of the reduced argument.
    u = np.mod(_QUARTER - _W0 * t, 4.0 * _QUARTER)
    sn, cn, _dn, _ph = ellipj(u, _K * _K)
    theta = 2.0 * np.arcsin(_K * sn)
    w = -2.0 * _K * _W0 * cn
    return np.column_stack([theta, w])


def _pendulum_rhs(damping: float):
    def rhs(_t, y):
        theta, w = y
        return [w, (-MASS * G * LENGTH * math.sin(theta) - damping * w) / (MASS * LENGTH**2)]

    return rhs


@functools.lru_cache(maxsize=None)
def _damped_pendulum_solution(t_end: float):
    return solve_ivp(
        _pendulum_rhs(PENDULUM_DAMPING),
        (0.0, t_end),
        [THETA0, 0.0],
        method="DOP853",
        rtol=REFERENCE_TOL,
        atol=REFERENCE_TOL,
        dense_output=True,
    ).sol


def damped_pendulum_reference(t: np.ndarray) -> np.ndarray:
    return _damped_pendulum_solution(float(t[-1]))(t).T


@functools.lru_cache(maxsize=None)
def _stop_pendulum_segments(t_end: float) -> tuple:
    """Integrate segment by segment, reversing w at each downward crossing of
    the stop, exactly as the model's `when theta < theta_stop` does. Each
    segment is `(t0, t1, dense)`; the restarted segment owns the event time's
    right limit."""

    def hit(_t, y):
        return y[0] - THETA_STOP

    hit.terminal = True
    hit.direction = -1.0
    rhs = _pendulum_rhs(0.0)
    segments = []
    t0, y0 = 0.0, np.array([THETA0, 0.0])
    while t0 < t_end:
        sol = solve_ivp(
            rhs,
            (t0, t_end),
            y0,
            method="DOP853",
            rtol=REFERENCE_TOL,
            atol=REFERENCE_TOL,
            dense_output=True,
            events=hit,
        )
        t1 = float(sol.t[-1])
        if t1 > t0:
            segments.append((t0, t1, sol.sol))
        if sol.status != 1:
            break
        y0 = sol.y_events[0][0].copy()
        y0[0] = THETA_STOP
        y0[1] = -y0[1]
        t0 = t1
    return tuple(segments)


def stop_pendulum_reference(t: np.ndarray) -> np.ndarray:
    out = np.full((len(t), 2), np.nan)
    for t0, t1, dense in _stop_pendulum_segments(float(t[-1])):
        mask = (t >= t0) & (t <= t1)
        if mask.any():
            out[mask] = dense(t[mask]).T
    return out


# --- LC ladder --------------------------------------------------------------


def ladder_matrix(resistance: float) -> np.ndarray:
    """x = [i[1..N], v[1..N]] with L = C = 1, as LCLadder writes it."""
    n = LADDER_SECTIONS
    a = np.zeros((2 * n, 2 * n))
    a[0, n] = -1.0
    for k in range(1, n):
        a[k, n + k - 1] = 1.0
        a[k, n + k] = -1.0
    for k in range(n):
        a[k, k] -= resistance
    for k in range(n - 1):
        a[n + k, k] = 1.0
        a[n + k, k + 1] = -1.0
    a[2 * n - 1, n - 1] = 1.0
    return a


def ladder_initial() -> np.ndarray:
    x0 = np.zeros(2 * LADDER_SECTIONS)
    x0[LADDER_SECTIONS] = 1.0
    return x0


def modal_solution(a: np.ndarray, x0: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    lam, vec = np.linalg.eig(a)
    coeff = np.linalg.solve(vec, x0.astype(complex))

    def solution(t: np.ndarray) -> np.ndarray:
        phase = np.exp(np.outer(t, lam))
        return np.real((phase * coeff) @ vec.T)

    return solution


LADDER_PERIOD = 2.0 * math.pi / float(
    np.min(np.abs(np.linalg.eigvals(ladder_matrix(0.0)).imag))
)


def ladder_energy(x: np.ndarray) -> np.ndarray:
    return 0.5 * np.sum(x**2, axis=1)


# --- Kepler -----------------------------------------------------------------

KEPLER_PERIOD = 2.0 * math.pi


def kepler_exact(t: np.ndarray) -> np.ndarray:
    e = KEPLER_E
    mean = np.mod(t, 2.0 * math.pi)
    ecc = mean + e * np.sin(mean)
    for _ in range(60):
        step = (ecc - e * np.sin(ecc) - mean) / (1.0 - e * np.cos(ecc))
        ecc -= step
        if np.max(np.abs(step)) < 1e-16:
            break
    root = math.sqrt(1.0 - e * e)
    denom = 1.0 - e * np.cos(ecc)
    return np.column_stack(
        [
            np.cos(ecc) - e,
            root * np.sin(ecc),
            -np.sin(ecc) / denom,
            root * np.cos(ecc) / denom,
        ]
    )


def kepler_energy(x: np.ndarray) -> np.ndarray:
    r = np.hypot(x[:, 0], x[:, 1])
    return 0.5 * (x[:, 2] ** 2 + x[:, 3] ** 2) - 1.0 / r


# --- rotational chain -------------------------------------------------------


def chain_stiffness() -> np.ndarray:
    n = CHAIN_N
    k = np.zeros((n, n))
    for i in range(n):
        k[i, i] = 2.0 * CHAIN_C if i < n - 1 else CHAIN_C
        if i + 1 < n:
            k[i, i + 1] = k[i + 1, i] = -CHAIN_C
    return k


def chain_matrix() -> np.ndarray:
    """x = [phi[1..5], w[1..5]]."""
    n = CHAIN_N
    a = np.zeros((2 * n, 2 * n))
    a[:n, n:] = np.eye(n)
    a[n:, :n] = -chain_stiffness() / CHAIN_J
    return a


def chain_initial() -> np.ndarray:
    x0 = np.zeros(2 * CHAIN_N)
    x0[CHAIN_N - 1] = 1.0
    return x0


CHAIN_PERIOD = 2.0 * math.pi / math.sqrt(
    float(np.min(np.linalg.eigvalsh(chain_stiffness()))) / CHAIN_J
)


def chain_energy(x: np.ndarray) -> np.ndarray:
    phi, w = x[:, :CHAIN_N], x[:, CHAIN_N:]
    stretch = np.diff(np.hstack([np.zeros((len(x), 1)), phi]), axis=1)
    return 0.5 * CHAIN_J * np.sum(w**2, axis=1) + 0.5 * CHAIN_C * np.sum(stretch**2, axis=1)


# --- registry ---------------------------------------------------------------

_LADDER_STATES = tuple(f"i[{k}]" for k in range(1, LADDER_SECTIONS + 1)) + tuple(
    f"v[{k}]" for k in range(1, LADDER_SECTIONS + 1)
)
_CHAIN_STATES = tuple(f"j{k}.phi" for k in range(1, CHAIN_N + 1)) + tuple(
    f"j{k}.w" for k in range(1, CHAIN_N + 1)
)

MODELS: dict[str, Model] = {
    m.key: m
    for m in [
        Model(
            "pendulum",
            "EnergyBench.mo",
            "EnergyBench.Pendulum",
            ("theta", "w"),
            PENDULUM_PERIOD,
            True,
            False,
            pendulum_energy,
            pendulum_exact,
        ),
        Model(
            "lc_ladder",
            "EnergyBench.mo",
            "EnergyBench.LCLadder",
            _LADDER_STATES,
            LADDER_PERIOD,
            True,
            False,
            ladder_energy,
            modal_solution(ladder_matrix(0.0), ladder_initial()),
        ),
        Model(
            "rot_chain",
            "RotationalChain.mo",
            "RotationalChain",
            _CHAIN_STATES,
            CHAIN_PERIOD,
            True,
            False,
            chain_energy,
            modal_solution(chain_matrix(), chain_initial()),
            needs_msl=True,
        ),
        Model(
            "kepler",
            "EnergyBench.mo",
            "EnergyBench.Kepler",
            ("x", "y", "vx", "vy"),
            KEPLER_PERIOD,
            True,
            False,
            kepler_energy,
            kepler_exact,
        ),
        Model(
            "damped_pendulum",
            "EnergyBench.mo",
            "EnergyBench.DampedPendulum",
            ("theta", "w"),
            PENDULUM_PERIOD,
            False,
            False,
            pendulum_energy,
            damped_pendulum_reference,
        ),
        Model(
            "damped_lc_ladder",
            "EnergyBench.mo",
            "EnergyBench.DampedLCLadder",
            _LADDER_STATES,
            LADDER_PERIOD,
            False,
            False,
            ladder_energy,
            modal_solution(ladder_matrix(LADDER_DAMPED_R), ladder_initial()),
        ),
        Model(
            "stop_pendulum",
            "EnergyBench.mo",
            "EnergyBench.StopPendulum",
            ("theta", "w"),
            PENDULUM_PERIOD,
            True,
            True,
            pendulum_energy,
            stop_pendulum_reference,
        ),
    ]
}
