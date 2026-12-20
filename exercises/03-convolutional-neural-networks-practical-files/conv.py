"""2D convolution with padding and stride, implemented in NumPy.

Fill in the sections marked ``TODO``. All arrays are single-channel images:
``x`` has shape ``(H, W)`` and the filter ``w`` has shape ``(F_H, F_W)``.

We use the deep-learning convention
``y[i, j] = sum_{k, m} w[k, m] * x_pad[i * stride + k, j * stride + m]``.
"""

import numpy as np


def output_size(size, kernel, padding=0, stride=1):
    """Return the output size along one dimension (already implemented)."""
    return (size + 2 * padding - kernel) // stride + 1


def conv2d_naive(x, w, padding=0, stride=1):
    """Return the 2D convolution of ``x`` with ``w`` using explicit loops.

    x: input of shape ``(H, W)``.
    w: filter of shape ``(F_H, F_W)``.
    padding: number of zeros added on every side.
    stride: step size of the filter.
    out: output of shape ``(H_out, W_out)``.
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    k_h, k_w = w.shape
    out_h = output_size(x.shape[0], k_h, padding, stride)
    out_w = output_size(x.shape[1], k_w, padding, stride)

    ######################################################
    ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
    ######################################################
    out = np.zeros((out_h, out_w))
    ######################################################
    ######################################################
    ######################################################

    return out


def im2col(x, k_h, k_w, padding=0, stride=1):
    """Rearrange all filter patches of ``x`` into columns.

    x: input of shape ``(H, W)``.
    k_h, k_w: filter height and width.
    padding, stride: convolution parameters.
    cols: array of shape ``(k_h * k_w, H_out * W_out)``. Column
        ``i * W_out + j`` contains the flattened patch for output cell
        ``(i, j)`` in row-major order.
    """
    x = np.asarray(x, dtype=float)
    out_h = output_size(x.shape[0], k_h, padding, stride)
    out_w = output_size(x.shape[1], k_w, padding, stride)

    ######################################################
    ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
    ######################################################
    cols = np.zeros((k_h * k_w, out_h * out_w))
    ######################################################
    ######################################################
    ######################################################

    return cols


def conv2d_im2col(x, w, padding=0, stride=1):
    """Return the 2D convolution of ``x`` with ``w`` using matrix multiplication.

    Hint: call ``im2col`` and multiply the flattened filter with the column
    matrix, then reshape the result to ``(H_out, W_out)``.
    """
    x = np.asarray(x, dtype=float)
    w = np.asarray(w, dtype=float)
    k_h, k_w = w.shape
    out_h = output_size(x.shape[0], k_h, padding, stride)
    out_w = output_size(x.shape[1], k_w, padding, stride)

    ######################################################
    ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
    ######################################################
    out = np.zeros((out_h, out_w))
    ######################################################
    ######################################################
    ######################################################

    return out
