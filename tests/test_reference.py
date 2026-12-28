import numpy as np
import numpy.typing as npt
from scipy.integrate import solve_ivp

from lorenz_gpu.reference import lorenz_rhs, simulate

state0 = np.array([[1.0, 1.0, 1.0]])
dt = 0.01
t_start = 0.0
t_end = 0.5
n_steps = round((t_end - t_start) / dt)


def lorenz_for_scipy(t: float, y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    y_array = np.array([y])
    state = lorenz_rhs(y_array)
    return state.ravel()


sol = solve_ivp(
    lorenz_for_scipy,
    (t_start, t_end),
    state0.ravel(),
    method="DOP853",  # Explicit Runge-Kutta method of order 8
    rtol=1e-13,
    atol=1e-14,
).y[:, -1]


def error_at(dt: float) -> float:
    n_steps = round((t_end - t_start) / dt)
    mine = simulate(state0, dt, n_steps).ravel()
    return np.max(np.abs(mine - sol))


def test_simulate_output():
    assert simulate(state0, dt, n_steps).shape == state0.shape


def test_lorenz_rhs():
    np.testing.assert_allclose(lorenz_rhs(state0), np.array([[0, 26, -5 / 3]]))


def test_scipy_comparison():
    mine = simulate(state0, dt, n_steps).ravel()
    print(f"max abs error: {error_at(dt)}")
    np.testing.assert_allclose(sol, mine, rtol=1e-3)


dts = [0.01, 0.005, 0.0025, 0.00125, 0.000625, 0.0003125]
errors = [error_at(dt) for dt in dts]
for i, error in enumerate(errors):
    q = error / errors[i - 1]
    print(f"{i}th error: {error}")
    print(f"quotient {i} = {q}")
    print(f"log2(q) = {np.log2(q)}\n")
