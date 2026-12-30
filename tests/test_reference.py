import numpy as np
import numpy.typing as npt
import pytest

from lorenz_gpu.reference import LorenzParams, lorenz_rhs, rk4_step, simulate

STATE0 = (1.0, 1.0, 1.0)
T_START = 0.0
T_END = 0.5
DT = 0.01
DEFAULT_LORENZ_PARAMS = LorenzParams()
NONSTANDARD_LORENZ_PARAMS = LorenzParams(sigma=12.0, rho=30.0, beta=3.0)


def as_state(point: tuple) -> npt.NDArray[np.float64]:
    return np.array([point], dtype=np.float64)


def steps_for(t_start: float, t_end: float, dt: float) -> int:
    return round((t_end - t_start) / dt)


def final_state(
    dt: float,
    params: LorenzParams = DEFAULT_LORENZ_PARAMS,
    point: tuple = STATE0,
    t_start: float = T_START,
    t_end: float = T_END,
) -> npt.NDArray[np.float64]:
    return simulate(as_state(point), dt, steps_for(t_start, t_end, dt), params).ravel()


def max_error(
    scipy_final, dt: float, params: LorenzParams = DEFAULT_LORENZ_PARAMS
) -> float:
    ref = scipy_final(STATE0, T_START, T_END, params)
    return float(np.max(np.abs(final_state(dt, params) - ref)))


# --- form, type and secondary effects ---


@pytest.mark.parametrize("n", [1, 7, 100])
def test_simulate_preserves_shape_and_dtype(n):
    state = np.random.default_rng(0).normal(size=(n, 3))
    out = simulate(state, DT, 10)
    assert out.shape == state.shape
    assert out.dtype == np.float64


def test_simulate_does_not_modify_input():
    state = np.random.default_rng(0).normal(size=(5, 3))
    before = state.copy()
    simulate(state, DT, 10)
    np.testing.assert_array_equal(state, before)


# --- equations ---


def test_lorenz_rhs_known_point():
    np.testing.assert_allclose(lorenz_rhs(as_state(STATE0)), [[0.0, 26.0, -5 / 3]])


def test_lorenz_rhs_origin_is_fixed_point():
    np.testing.assert_array_equal(lorenz_rhs(as_state((0.0, 0.0, 0.0))), [[0, 0, 0]])


# --- scipy comparison ---


def test_scipy_comparison(scipy_final):
    np.testing.assert_allclose(
        final_state(DT),
        scipy_final(STATE0, T_START, T_END, DEFAULT_LORENZ_PARAMS),
        rtol=1e-3,
        atol=1e-6,
    )


def test_nonstandard_params_match_scipy(scipy_final):
    dt = 0.005
    mine = final_state(dt, NONSTANDARD_LORENZ_PARAMS)
    np.testing.assert_allclose(
        mine,
        scipy_final(STATE0, T_START, T_END, NONSTANDARD_LORENZ_PARAMS),
        rtol=1e-3,
        atol=1e-6,
    )
    # Guard: if params were ignored somewhere, both runs would coincide.
    assert not np.allclose(mine, final_state(dt, DEFAULT_LORENZ_PARAMS), rtol=1e-3)


# --- vectorization ---


def test_trajectories_are_independent():
    rng = np.random.default_rng(0)
    states = rng.uniform([-15, -15, 5], [15, 15, 40], size=(5, 3))
    together = simulate(states, DT, 50)
    separate = np.vstack([simulate(s.reshape(1, 3), DT, 50) for s in states])
    np.testing.assert_allclose(together, separate, rtol=1e-12, atol=1e-12)


# --- input validation ---
@pytest.mark.parametrize(
    "bad_state", [np.zeros(3), np.zeros((4, 2)), np.zeros((2, 3, 1))]
)
def test_rhs_rejects_bad_shape(bad_state):
    with pytest.raises(ValueError):
        lorenz_rhs(bad_state)


@pytest.mark.parametrize("dt", [0.0, -0.01])
def test_rejects_non_positive_dt(dt):
    with pytest.raises(ValueError):
        rk4_step(as_state(STATE0), dt)
    with pytest.raises(ValueError):
        simulate(as_state(STATE0), dt, 10)


@pytest.mark.parametrize("n_steps", [0, -3])
def test_rejects_non_positive_n_steps(n_steps):
    with pytest.raises(ValueError):
        simulate(as_state(STATE0), DT, n_steps)


@pytest.mark.parametrize("n_steps", [1.5, "10", True])
def test_rejects_non_integer_n_steps(n_steps):
    with pytest.raises(TypeError):
        simulate(as_state(STATE0), DT, n_steps)


# --- convergence order ---

CONVERGENCE_DTS = [0.005, 0.0025, 0.00125, 0.000625, 0.0003125]


def test_convergence_order(scipy_final):
    errors = np.array([max_error(scipy_final, dt) for dt in CONVERGENCE_DTS])
    slope = np.polyfit(np.log(CONVERGENCE_DTS), np.log(errors), 1)[0]
    ratios = errors[:-1] / errors[1:]  # coarse / fine
    assert 3.8 < slope < 4.3
    assert np.all((ratios > 12) & (ratios < 20))
