"""Finite-difference gradient check for the layers and the loss.

Run with ``uv run python gradient_check.py``. A relative error below 1e-6
means the implementation is probably correct.
"""

import sys

import numpy as np

from mlp.layers import Dense, Sigmoid
from mlp.losses import mean_squared_error


def relative_error(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    denominator = np.linalg.norm(a) + np.linalg.norm(b)
    if denominator == 0.0:
        return 0.0
    return float(np.linalg.norm(a - b) / denominator)


def numerical_gradient(function, x, eps=1e-5):
    """Estimate the gradient of ``function`` at ``x`` with central differences."""
    grad = np.zeros_like(x, dtype=float)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        index = it.multi_index
        old_value = x[index]

        x[index] = old_value + eps
        positive = function()
        x[index] = old_value - eps
        negative = function()
        x[index] = old_value

        grad[index] = (positive - negative) / (2.0 * eps)
        it.iternext()
    return grad


def check_dense():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 5))
    layer = Dense(5, 3, rng=rng)
    delta = rng.normal(size=(4, 3))

    layer.forward(x)
    dx = layer.backward(delta)
    dw = layer.dw.copy()
    db = layer.db.copy()

    num_dw = numerical_gradient(lambda: np.sum(layer.forward(x) * delta), layer.w)
    num_db = numerical_gradient(lambda: np.sum(layer.forward(x) * delta), layer.b)
    num_dx = numerical_gradient(lambda: np.sum(layer.forward(x) * delta), x)

    return {
        "Dense dx": relative_error(dx, num_dx),
        "Dense dw": relative_error(dw, num_dw),
        "Dense db": relative_error(db, num_db),
    }


def check_sigmoid():
    rng = np.random.default_rng(1)
    layer = Sigmoid()
    x = rng.uniform(-1.5, 1.5, size=(4, 5))
    delta = rng.normal(size=(4, 5))

    layer.forward(x)
    dx = layer.backward(delta)
    num_dx = numerical_gradient(lambda: np.sum(layer.forward(x) * delta), x)

    return {"Sigmoid dx": relative_error(dx, num_dx)}


def check_loss():
    rng = np.random.default_rng(2)
    y_hat = rng.uniform(0.05, 0.95, size=(6, 1))
    y = rng.integers(0, 2, size=(6, 1)).astype(float)

    _, dy_hat = mean_squared_error(y_hat, y)
    num_dy_hat = numerical_gradient(
        lambda: mean_squared_error(y_hat, y)[0],
        y_hat,
    )
    return {"MSE loss": relative_error(dy_hat, num_dy_hat)}


def main():
    results = {}
    results.update(check_sigmoid())
    results.update(check_dense())
    results.update(check_loss())

    failed = False
    print("Gradient check (relative error, should be < 1e-6):")
    for name, error in results.items():
        status = "OK" if error < 1e-6 else "FAIL"
        if error >= 1e-6:
            failed = True
        print(f"  {name:28s} {error:10.3e}  {status}")

    if failed:
        print("\nSome gradients failed. Check the TODO sections in mlp/layers.py and mlp/losses.py.")
        sys.exit(1)

    print("\nAll gradients look good.")


if __name__ == "__main__":
    main()
