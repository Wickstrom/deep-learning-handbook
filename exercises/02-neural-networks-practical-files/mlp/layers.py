"""Dense layers and activation functions.

Fill in the sections marked ``TODO``. All arrays use the convention
``(batch_size, features)``: one row per sample.
"""

import numpy as np


class Dense:
    """Fully connected layer: ``y = x W + b``."""

    def __init__(self, dim_in, dim_out, rng=None, init="he"):
        if rng is None:
            rng = np.random.default_rng()
        self.dim_in = dim_in
        self.dim_out = dim_out

        if init == "he":
            scale = np.sqrt(2.0 / dim_in)
        elif init == "xavier":
            scale = np.sqrt(1.0 / dim_in)
        else:
            raise ValueError(f"unknown init: {init}")

        self.w = rng.normal(0.0, scale, (dim_in, dim_out))
        self.b = np.zeros(dim_out)
        self.dw = None
        self.db = None
        self.store = None

    def forward(self, x):
        """Return ``x W + b`` and store ``x`` for the backward pass.

        x: input of shape ``(N, dim_in)``.
        out: output of shape ``(N, dim_out)``.
        """
        self.store = x

        ######################################################
        ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
        ######################################################
        out = np.random.default_rng(0).random((x.shape[0], self.dim_out))
        ######################################################
        ######################################################
        ######################################################

        return out

    def backward(self, delta):
        """Backpropagate ``delta`` through the layer.

        delta: gradient of the loss with respect to the output,
            shape ``(N, dim_out)``.
        dx: gradient of the loss with respect to the input,
            shape ``(N, dim_in)``.
        """
        x = self.store

        ######################################################
        ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
        ######################################################
        rng = np.random.default_rng(0)
        self.dw = rng.random(self.w.shape)
        self.db = rng.random(self.b.shape)
        dx = rng.random(x.shape)
        ######################################################
        ######################################################
        ######################################################

        return dx

    def step(self, learning_rate):
        """Apply one gradient-descent update (already implemented)."""
        self.w -= learning_rate * self.dw
        self.b -= learning_rate * self.db


class ReLU:
    """Rectified linear unit: ``max(0, x)``."""

    def forward(self, x):
        """Return ``max(0, x)`` and store ``x`` for the backward pass."""
        self.store = x

        ######################################################
        ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
        ######################################################
        out = np.random.default_rng(0).random(x.shape)
        ######################################################
        ######################################################
        ######################################################

        return out

    def backward(self, delta):
        """Return the gradient with respect to the input."""
        x = self.store

        ######################################################
        ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
        ######################################################
        dx = np.random.default_rng(0).random(x.shape)
        ######################################################
        ######################################################
        ######################################################

        return dx


class Tanh:
    """Hyperbolic tangent activation: ``tanh(x)``."""

    def forward(self, x):
        """Return ``tanh(x)`` and store ``x`` for the backward pass."""
        self.store = x

        ######################################################
        ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
        ######################################################
        out = np.random.default_rng(0).random(x.shape)
        ######################################################
        ######################################################
        ######################################################

        return out

    def backward(self, delta):
        """Return the gradient with respect to the input."""
        x = self.store

        ######################################################
        ######## REPLACE NEXT PART WITH YOUR SOLUTION ########
        ######################################################
        dx = np.random.default_rng(0).random(x.shape)
        ######################################################
        ######################################################
        ######################################################

        return dx
