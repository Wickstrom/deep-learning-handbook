"""Mean squared error loss for the sigmoid output.

Fill in the section marked ``TODO``.
"""

import numpy as np


def mean_squared_error(y_hat, y):
    """Return mean squared error and its gradient with respect to ``y_hat``.

    y_hat: predicted probabilities of shape ``(N, 1)``.
    y: true labels (0 or 1) of shape ``(N, 1)``.
    loss: scalar, ``mean((y_hat - y) ** 2)``.
    dy_hat: array of shape ``(N, 1)``, gradient of the loss with respect
        to ``y_hat``.
    """
    ######################################################
    ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
    ######################################################
    loss = 0.0
    dy_hat = np.full_like(y_hat, 0.5, dtype=float)
    ######################################################
    ######################################################
    ######################################################

    return loss, dy_hat
