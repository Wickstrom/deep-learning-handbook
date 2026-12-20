"""Load a small two-dimensional classification dataset from scikit-learn."""

import numpy as np
from sklearn.datasets import make_circles, make_moons


def load_dataset(name="moons", n_train=1000, n_test=1000, noise=0.1, seed=42):
    """Return standardized ``x_train, y_train, x_test, y_test`` arrays.

    name: ``"moons"`` or ``"circles"``.
    n_train / n_test: number of training and test samples.
    noise: Gaussian noise added by scikit-learn.
    seed: random seed for data generation and shuffling.
    """
    n_samples = n_train + n_test
    if name == "moons":
        x, y = make_moons(n_samples=n_samples, noise=noise, random_state=seed)
    elif name == "circles":
        x, y = make_circles(
            n_samples=n_samples,
            noise=noise,
            factor=0.5,
            random_state=seed,
        )
    else:
        raise ValueError(f"unknown dataset: {name}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(n_samples)
    x = x[order]
    y = y[order]

    x_train, y_train = x[:n_train], y[:n_train]
    x_test, y_test = x[n_train : n_train + n_test], y[n_train : n_train + n_test]

    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    x_train = (x_train - mean) / std
    x_test = (x_test - mean) / std

    return x_train, y_train, x_test, y_test
