"""Bounded minimization with the Whale Optimization Algorithm (Mirjalili & Lewis, 2016)."""
import numpy as np


def woa_minimize(objective, bounds, n_whales=15, n_iter=30, b=1.0, seed=42):
    """Return the best position, objective value and best-so-far history."""
    rng = np.random.default_rng(seed)
    low, high = np.array(bounds, dtype=float).T
    X = rng.uniform(low, high, size=(n_whales, len(low)))
    fitness = np.array([objective(x) for x in X])
    best, best_f = X[fitness.argmin()].copy(), fitness.min()
    history = [best_f]

    for t in range(n_iter):
        a = 2 - 2 * t / n_iter  # Reduce the search radius over successive iterations.
        for i in range(n_whales):
            A = 2 * a * rng.random(len(low)) - a
            C = 2 * rng.random(len(low))
            if rng.random() < 0.5:
                # Move toward the best point or explore around a random peer.
                ref = best if np.all(np.abs(A) < 1) else X[rng.integers(n_whales)]
                new = ref - A * np.abs(C * ref - X[i])
            else:
                # Follow a spiral around the best point.
                s = rng.uniform(-1, 1)
                new = np.abs(best - X[i]) * np.exp(b * s) * np.cos(2 * np.pi * s) + best
            X[i] = np.clip(new, low, high)
            f = objective(X[i])
            if f < best_f:
                best, best_f = X[i].copy(), f
        history.append(best_f)
    return best, best_f, history
