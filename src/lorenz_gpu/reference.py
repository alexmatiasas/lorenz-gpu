"""
Define a Lorenz system of three differential equations
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class LorenzParams:
    sigma: float = 10.0
    rho: float = 28.0
    beta: float = 8.0 / 3


def lorenz_rhs(
    state: npt.NDArray[np.float64], params: LorenzParams = LorenzParams()
) -> npt.NDArray[np.float64]:
    """
    This function receives an array (N, 3) and returns derivatives with no for loop over N.

    Lorenz equations:
    - dx / dt = sigma * (y - x)
    - dy / dt = x * (rho - z) - y
    - dz / dt = x * y - beta * z
    """
    if state.ndim != 2 or state.shape[1] != 3:
        raise ValueError(
            f"The dimensions of the state are different that 2 (state.ndim = {state.ndim}) or the shape is distinct to (N, 3) (state.shape = {state.shape})"
        )

    x, y, z = state[:, 0], state[:, 1], state[:, 2]
    dx = params.sigma * (y - x)
    dy = x * (params.rho - z) - y
    dz = x * y - params.beta * z
    out = np.stack([dx, dy, dz], axis=1)

    assert out.shape == state.shape, (
        f"Not obtained the same shape from state ({state.shape})  for the output ({out.shape})"
    )
    return out


def rk4_step(
    state: npt.NDArray[np.float64], dt: float, params: LorenzParams = LorenzParams()
) -> npt.NDArray[np.float64]:
    """
    This function calculates the coefficients for the runge kutta method of 4th order
    and then returns de results for the next step of the procedure

    Input:
        state: initial state of the system
        dt: step of time for the procedure
        params: LorenzParams used for the Lorenz problem we're solving trough this
        method
    Out:
        array that represents the state of the next step
    """
    if dt <= 0:
        raise ValueError("dt must be greater than 0")
    k1 = lorenz_rhs(state, params)
    k2 = lorenz_rhs(state + k1 * dt / 2, params)
    k3 = lorenz_rhs(state + k2 * dt / 2, params)
    k4 = lorenz_rhs(state + k3 * dt, params)
    out = state + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6

    return out


def simulate(
    state0: npt.NDArray[np.float64],
    dt: float,
    n_steps: int,
    params: LorenzParams = LorenzParams(),
) -> npt.NDArray[np.float64]:
    """
    Simulate the runge kutta 4th order for the lorenz equation for a n_steps amount of loop
    and a determined step size dt.
    Input:
        state0: initial state of the system represented by a numpy array
        dt: size step for the procedure of the runge kutta method
        n_steps: amount of stepts till the ending time
        params: LorenzParams for the determined Lorenz equation we're solving
    Out:
        array that represents the final state for the system after n_steps steps of size dt.
    """
    if dt <= 0:
        raise ValueError("dt must be greater than 0")
    elif not isinstance(n_steps, int) or isinstance(n_steps, bool):
        raise TypeError(
            f"n_steps must be an integer, received {type(n_steps).__name__}"
        )
    elif n_steps <= 0:
        raise ValueError("n_steps must be greater than 0")

    state = np.asarray(state0, dtype=np.float64)
    for _ in range(n_steps):
        state = rk4_step(state, dt, params)

    return state
