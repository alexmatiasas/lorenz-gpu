from functools import cache

import numpy as np
import numpy.typing as npt
import pytest
from scipy.integrate import solve_ivp

from lorenz_gpu.reference import LorenzParams, lorenz_rhs


@pytest.fixture(scope="session")
def scipy_final():
    """Return a function that gives the high-precision SciPy reference.

    Each (state0, t_start, t_end, params) combination is integrated only once per session.
    """

    @cache
    def _compute(
        state0: tuple[float, float, float],
        t_start: float,
        t_end: float,
        params: LorenzParams,
    ) -> npt.NDArray[np.float64]:
        def rhs(t: float, y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
            return lorenz_rhs(y.reshape(1, 3), params).ravel()

        sol = solve_ivp(
            rhs, (t_start, t_end), state0, method="DOP853", rtol=1e-13, atol=1e-14
        )

        assert sol.success, sol.message

        final = sol.y[:, -1]
        final.setflags(write=False)  # shared between tests: make it read only
        return final

    return _compute
