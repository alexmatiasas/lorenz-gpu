"""
Define a Lorenz system of three differential equations
"""

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

dt = 0.01
N = 10_000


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
    if state.ndim != 2 and state.shape[1] != 3:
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
    This uses the previous function
    """
    if dt <= 0:
        raise ValueError("dt must be greater than 0")
    k1 = lorenz_rhs(state, params)
    k2 = lorenz_rhs(state + k1 * dt / 2, params)
    k3 = lorenz_rhs(state + k2 * dt / 2, params)
    k4 = lorenz_rhs(state + k3 * dt, params)
    out = state + (k1 + 2 * k2 + 2 * k3 + k4) * dt / 6

    assert out.shape == state.shape, (
        f"Not obtained the same shape from state ({state.shape})  for the output ({out.shape})"
    )

    return out


def simulate(
    state0: npt.NDArray[np.float64],
    dt: float,
    n_steps: int,
    params: LorenzParams = LorenzParams(),
) -> npt.NDArray[np.float64]:
    """
    Returns the final state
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
    for step in range(n_steps):
        state = rk4_step(state, dt, params)

    return state


def main():
    simulate(np.array([[1, 1, 1]]), 0.01, 100)


if __name__ == "__main__":
    main()
