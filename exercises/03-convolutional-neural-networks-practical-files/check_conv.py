"""Checks for the convolution implementations.

Run with ``uv run python check_conv.py``. Every check must pass.
"""

import sys

import numpy as np
from scipy.signal import correlate2d

from conv import conv2d_im2col, conv2d_naive, im2col, output_size
from data import EDGE_FILTERS, make_test_image


def reference_conv2d(x, w, padding=0, stride=1):
    """Reference cross-correlation using scipy (for the checks only)."""
    x_pad = np.pad(x, padding) if padding > 0 else x
    valid = correlate2d(x_pad, w, mode="valid")
    return valid[::stride, ::stride]


def assert_close(actual, expected, message, tol=1e-10):
    actual = np.asarray(actual, dtype=float)
    expected = np.asarray(expected, dtype=float)
    if actual.shape != expected.shape:
        raise AssertionError(
            f"{message}: shape {actual.shape}, expected {expected.shape}"
        )
    error = np.max(np.abs(actual - expected))
    if error > tol:
        raise AssertionError(f"{message}: max abs error {error:.3e}")


def test_shapes():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(9, 9))
    cases = [
        (3, 3, 0, 1),
        (3, 3, 1, 1),
        (3, 3, 1, 2),
        (2, 2, 0, 2),
        (5, 5, 2, 1),
    ]
    for k_h, k_w, padding, stride in cases:
        w = rng.normal(size=(k_h, k_w))
        out_h = output_size(x.shape[0], k_h, padding, stride)
        out_w = output_size(x.shape[1], k_w, padding, stride)

        naive = conv2d_naive(x, w, padding=padding, stride=stride)
        if naive.shape != (out_h, out_w):
            raise AssertionError(
                f"conv2d_naive shape {naive.shape}, expected {(out_h, out_w)}"
            )

        fast = conv2d_im2col(x, w, padding=padding, stride=stride)
        if fast.shape != (out_h, out_w):
            raise AssertionError(
                f"conv2d_im2col shape {fast.shape}, expected {(out_h, out_w)}"
            )

        cols = im2col(x, k_h, k_w, padding=padding, stride=stride)
        if cols.shape != (k_h * k_w, out_h * out_w):
            raise AssertionError(
                f"im2col shape {cols.shape}, expected {(k_h * k_w, out_h * out_w)}"
            )


def test_delta_filter():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(8, 8))
    delta = np.zeros((3, 3))
    delta[1, 1] = 1.0
    assert_close(
        conv2d_naive(x, delta, padding=1),
        x,
        "delta filter through conv2d_naive",
    )
    assert_close(
        conv2d_im2col(x, delta, padding=1),
        x,
        "delta filter through conv2d_im2col",
    )


def test_reference():
    rng = np.random.default_rng(2)
    x = rng.normal(size=(10, 12))
    w = rng.normal(size=(3, 3))
    cases = [
        dict(padding=0, stride=1),
        dict(padding=1, stride=1),
        dict(padding=1, stride=2),
        dict(padding=2, stride=3),
    ]
    for kwargs in cases:
        expected = reference_conv2d(x, w, **kwargs)
        assert_close(
            conv2d_naive(x, w, **kwargs),
            expected,
            f"conv2d_naive vs reference {kwargs}",
        )
        assert_close(
            conv2d_im2col(x, w, **kwargs),
            expected,
            f"conv2d_im2col vs reference {kwargs}",
        )


def test_im2col_values():
    x = np.arange(16, dtype=float).reshape(4, 4)
    cols = im2col(x, 2, 2, padding=0, stride=1)
    if cols.shape != (4, 9):
        raise AssertionError(f"im2col shape {cols.shape}, expected (4, 9)")
    assert_close(
        cols[:, 0],
        [0.0, 1.0, 4.0, 5.0],
        "first im2col column",
    )


def test_edge_filter():
    image = make_test_image(32)
    vertical = EDGE_FILTERS["vertical"]
    response = conv2d_im2col(image, vertical, padding=1, stride=1)
    if response.shape != image.shape:
        raise AssertionError(
            f"edge response shape {response.shape}, expected {image.shape}"
        )
    if np.max(np.abs(response)) <= 0.0:
        raise AssertionError("edge response is all zero")
    assert_close(
        response,
        reference_conv2d(image, vertical, padding=1, stride=1),
        "edge filter vs reference",
    )


def main():
    checks = {
        "output shapes": test_shapes,
        "delta filter": test_delta_filter,
        "scipy reference": test_reference,
        "im2col layout": test_im2col_values,
        "edge filter": test_edge_filter,
    }

    failed = False
    print("Convolution checks:")
    for name, check in checks.items():
        try:
            check()
        except Exception as exc:
            failed = True
            print(f"  {name:20s} FAIL  {exc}")
        else:
            print(f"  {name:20s} OK")

    if failed:
        print("\nSome checks failed. Check the TODO sections in conv.py.")
        sys.exit(1)

    print("\nAll checks passed.")


if __name__ == "__main__":
    main()
