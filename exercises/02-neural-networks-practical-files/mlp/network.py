"""Multilayer perceptron built from the layers in ``layers.py``.

This file is complete. You only need to fill in ``layers.py`` and
``losses.py``.
"""

import numpy as np

from .layers import Dense, ReLU, Tanh
from .losses import softmax, softmax_cross_entropy

ACTIVATIONS = {
    "relu": ReLU,
    "tanh": Tanh,
}


class MLP:
    """Two hidden layers followed by a two-class softmax output."""

    def __init__(
        self,
        hidden_sizes=(16, 16),
        activation="relu",
        init="he",
        seed=0,
    ):
        if activation not in ACTIVATIONS:
            raise ValueError(f"unknown activation: {activation}")
        if len(hidden_sizes) != 2:
            raise ValueError("this exercise uses exactly two hidden layers")

        rng = np.random.default_rng(seed)
        activation_cls = ACTIVATIONS[activation]
        sizes = [2, hidden_sizes[0], hidden_sizes[1], 2]

        self.layers = []
        for i, (dim_in, dim_out) in enumerate(zip(sizes[:-1], sizes[1:])):
            self.layers.append(Dense(dim_in, dim_out, rng=rng, init=init))
            if i < len(sizes) - 2:
                self.layers.append(activation_cls())

        self.history = {
            "loss": [],
            "train_acc": [],
            "test_acc": [],
        }

    def forward(self, x):
        """Run the forward pass and return the output logits."""
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dlogits):
        """Run the backward pass and return the gradient with respect to x."""
        for layer in reversed(self.layers):
            dlogits = layer.backward(dlogits)
        return dlogits

    def step(self, learning_rate):
        """Update all trainable layers with gradient descent."""
        for layer in self.layers:
            if isinstance(layer, Dense):
                layer.step(learning_rate)

    def predict_proba(self, x):
        """Return class probabilities of shape ``(N, 2)``."""
        return softmax(self.forward(x))

    def predict(self, x):
        """Return predicted class labels of shape ``(N,)``."""
        return np.argmax(self.predict_proba(x), axis=1)

    def accuracy(self, x, y):
        """Return classification accuracy on ``(x, y)``."""
        return float(np.mean(self.predict(x) == y))

    def train(
        self,
        x_train,
        y_train,
        x_test,
        y_test,
        epochs=100,
        batch_size=32,
        learning_rate=0.1,
        verbose=True,
    ):
        """Train with mini-batch gradient descent and record the history."""
        n_samples = x_train.shape[0]
        rng = np.random.default_rng(0)

        for epoch in range(1, epochs + 1):
            order = rng.permutation(n_samples)
            total_loss = 0.0
            n_batches = 0

            for start in range(0, n_samples, batch_size):
                idx = order[start : start + batch_size]
                x_batch = x_train[idx]
                y_batch = y_train[idx]

                logits = self.forward(x_batch)
                loss, dlogits = softmax_cross_entropy(logits, y_batch)
                self.backward(dlogits)
                self.step(learning_rate)

                total_loss += float(loss)
                n_batches += 1

            train_acc = self.accuracy(x_train, y_train)
            test_acc = self.accuracy(x_test, y_test)
            mean_loss = total_loss / n_batches
            self.history["loss"].append(mean_loss)
            self.history["train_acc"].append(train_acc)
            self.history["test_acc"].append(test_acc)

            if verbose and (epoch == 1 or epoch % 10 == 0 or epoch == epochs):
                print(
                    f"Epoch {epoch:3d} | loss {mean_loss:.4f} | "
                    f"train acc {train_acc:.3f} | test acc {test_acc:.3f}"
                )

        return self.history
