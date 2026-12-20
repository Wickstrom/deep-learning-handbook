"""Synthetic test image and edge-detection filters.

This file is complete.
"""

import numpy as np


def make_test_image(size=64):
    """Return a grayscale ``(size, size)`` test image with simple shapes."""
    image = np.zeros((size, size), dtype=float)
    yy, xx = np.mgrid[0:size, 0:size]

    # Bright rectangle in the upper-left corner.
    image[size // 6 : size // 2, size // 5 : size // 2] = 1.0

    # Bright disk in the lower-right corner.
    center_y, center_x = int(0.68 * size), int(0.68 * size)
    radius = max(3, size // 7)
    image[(yy - center_y) ** 2 + (xx - center_x) ** 2 <= radius**2] = 0.8

    # Diagonal stripe.
    image[np.abs(yy - xx) <= max(1, size // 32)] = 0.5

    return image


# Prewitt edge detectors from the course exercises:
# "horizontal" responds to horizontal edges, "vertical" to vertical edges.
EDGE_FILTERS = {
    "horizontal": np.array(
        [
            [-1.0, -2.0, -1.0],
            [0.0, 0.0, 0.0],
            [1.0, 2.0, 1.0],
        ]
    ),
    "vertical": np.array(
        [
            [-1.0, 0.0, 1.0],
            [-2.0, 0.0, 2.0],
            [-1.0, 0.0, 1.0],
        ]
    ),
}
