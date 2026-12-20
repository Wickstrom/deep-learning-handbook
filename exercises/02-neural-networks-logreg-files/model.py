"""Logistic regression model.

This file is complete. You only need to fill in the training and evaluation
loops in ``train.py``.
"""

import numpy as np


class LogisticRegression:
    """Logistic regression: ``y_hat = sigmoid(x w + b)`` with mean squared error.

    This uses the same pieces as the Lecture 1 practical exercise: a sigmoid
    output and the mean squared error loss.
    """

    def __init__(self, n_features=2, seed=0):
        rng = np.random.default_rng(seed)
        self.w = rng.normal(0.0, 0.01, size=n_features)
        self.b = 0.0
        self.dw = None
        self.db = None

    def forward(self, x):
        """Return the sigmoid output (probability of class 1) for each row.

        x: input of shape ``(N, n_features)``.
        probs: array of shape ``(N,)`` with values in ``(0, 1)``.
        """
        z = x @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def loss(self, x, y):
        """Return the mean squared error ``mean((probs - y) ** 2)``."""
        probs = self.forward(x)
        return float(np.mean((probs - y) ** 2))

    def loss_and_grad(self, x, y):
        """Return the mean squared error and store the gradients ``dw``, ``db``.

        x: input of shape ``(N, n_features)``.
        y: integer labels of shape ``(N,)`` with values 0 or 1.
        """
        n_samples = x.shape[0]
        probs = self.forward(x)
        loss = np.mean((probs - y) ** 2)

        dprobs = 2.0 * (probs - y) / n_samples
        dz = dprobs * probs * (1.0 - probs)
        self.dw = x.T @ dz
        self.db = float(np.sum(dz))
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
