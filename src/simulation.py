import numpy as np
import numpy.typing as npt

def simulate_gbm(
        S0: float,
        mu_annual: float,
        sigma_annual: float,
        T: float,
        N: int,
        n_paths: int,
        seed: int | None = None
    ) -> npt.NDArray[np.float64]:
        rng = np.random.default_rng(seed)

        N = int(N)
        dt = T / N
        z = rng.standard_normal((n_paths, N))

        log_increments = (
            (mu_annual - 0.5 * sigma_annual**2) * dt
            + sigma_annual * np.sqrt(dt) * z
        )

        paths = np.zeros((n_paths, N + 1))
        paths[:, 0] = S0
        paths[:, 1:] = S0 * np.exp(np.cumsum(log_increments, axis=1))
        return paths