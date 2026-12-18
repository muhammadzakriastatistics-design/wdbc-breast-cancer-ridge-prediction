import numpy as np

def mc_shap(f, A, M=200, seed=0):
    """Shapley values on the log-odds scale: for each draw use a random feature order and a random background row (marginal expectation)."""
    n, p = A.shape
    rng = np.random.default_rng(seed); S = np.zeros_like(A, dtype=float)
    for _ in range(M):
        order = rng.permutation(p); bg = A[rng.integers(0, n, n)]
        cur = bg.copy(); prev = f(cur)
        for j in order:
            cur[:, j] = A[:, j]; new = f(cur); S[:, j] += new - prev; prev = new
    return S / M

