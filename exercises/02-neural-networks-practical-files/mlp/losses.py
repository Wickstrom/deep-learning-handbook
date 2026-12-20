"""Softmax and cross-entropy loss.

Fill in the sections marked ``TODO``.
"""

import numpy as np


def softmax(logits):
    """Return class probabilities for each row of ``logits``.

    logits: array of shape ``(N, C)``.
    probs: array of shape ``(N, C)``, where each row sums to 1.

    Hint: subtract the row maximum before taking ``exp`` to avoid overflow.
    """
    ######################################################
    ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
    ######################################################
    probs = np.full_like(logits, 1.0 / logits.shape[1], dtype=float)
    ######################################################
    ######################################################
    ######################################################

    return probs


def softmax_cross_entropy(logits, y):
    """Return mean cross-entropy loss and its gradient with respect to logits.

    logits: array of shape ``(N, C)``.
    y: integer class labels of shape ``(N,)``.
    loss: scalar, the mean negative log-likelihood.
    dlogits: array of shape ``(N, C)``, gradient of the loss with respect
        to ``logits``.
    """
    probs = softmax(logits)

    ######################################################
    ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
    ######################################################
    loss = 0.0
    dlogits = np.full_like(logits, 0.5)
    ######################################################
    ######################################################
    ######################################################

    return loss, dlogits
