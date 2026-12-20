"""Logistic regression model.

This file is complete. You only need to fill in the training and evaluation
loops in ``train.py``.
"""

import numpy as np


class LogisticRegression:
    """Binary logistic regression: ``p(y=1|x) = sigmoid(x w + b)``."""

    def __init__(self, n_features=2, seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0.0, 0.01, size=n_features)
        self.b = 0.0
        self.dw = None
        self.db = None

    def forward(self, x):
        """Return the probability of class 1 for each row of ``x``.

        x: input of shape ``(N, n_features)``.
        probs: array of shape ``(N,)`` with values in ``(0, 1)``.
        """
        z = x @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def loss(self, x, y):
        """Return the mean binary cross-entropy loss on ``(x, y)``."""
        probs = self.forward(x)
        eps = 1e-12
        return float(
            -np.mean(y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps))
        )

    def loss_and_grad(self, x, y):
        """Return the mean loss and store the gradients ``dw`` and ``db``.

        x: input of shape ``(N, n_features)``.
        y: integer labels of shape ``(N,)`` with values 0 or 1.
        """
        n_samples = x.shape[0]
        probs = self.forward(x)
        eps = 1e-12
        loss = -np.mean(
            y * np.log(probs + eps) + (1.0 - y) * np.log(1.0 - probs + eps)
        )

        dprobs = (probs - y) / n_samples
        self.dw = x.T @ dprobs
        self.db = float(np.sum(dprobs))
        return float(loss)

    def step(self, learning_rate):
        """Apply one gradient-descent update (already implemented)."""
        self.w -= learning_rate * self.dw
        self.b -= learning_rate * self.db

    def predict(self, x):
        """Return predicted class labels of shape ``(N,)``."""
        return (self.forward(x) >= 0.5).astype(int)

    def accuracy(self, x, y):
        """Return classification accuracy on ``(x, y)``."""
        return float(np.mean(self.predict(x) == y))
