"""Multilayer perceptron built from the layers in ``layers.py``.

This file is complete. You only need to fill in ``layers.py`` and
``losses.py``.
"""

import numpy as np

from .layers import Dense, Sigmoid
from .losses import mean_squared_error


class MLP:
    """Two sigmoid hidden layers followed by a sigmoid output neuron."""

    def __init__(
        self,
        hidden_sizes=(16, 16),
        init="xavier",
        seed=0,
    ):
        if len(hidden_sizes) != 2:
            raise ValueError("this exercise uses exactly two hidden layers")

        rng = np.random.default_rng(seed)
        sizes = [2, hidden_sizes[0], hidden_sizes[1], 1]

        self.layers = []
        for dim_in, dim_out in zip(sizes[:-1], sizes[1:]):
            self.layers.append(Dense(dim_in, dim_out, rng=rng, init=init))
            self.layers.append(Sigmoid())

        self.history = {
            "loss": [],
            "train_acc": [],
            "test_acc": [],
        }

    def forward(self, x):
        """Run the forward pass and return output probabilities of shape ``(N, 1)``."""
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dy_hat):
        """Run the backward pass and return the gradient with respect to x."""
        for layer in reversed(self.layers):
            dy_hat = layer.backward(dy_hat)
        return dy_hat

    def step(self, learning_rate):
        """Update all dense layers with gradient descent."""
        for layer in self.layers:
            if isinstance(layer, Dense):
                layer.step(learning_rate)

    def predict_proba(self, x):
        """Return the probability of class 1, shape ``(N, 1)``."""
        return self.forward(x)

    def predict(self, x):
        """Return predicted class labels (0 or 1) of shape ``(N,)``."""
        return (self.predict_proba(x)[:, 0] >= 0.5).astype(int)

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
        learning_rate=0.5,
        verbose=True,
    ):
        """Train with mini-batch gradient descent and record the history."""
        x_train = np.asarray(x_train, dtype=float)
        x_test = np.asarray(x_test, dtype=float)
        y_train = np.asarray(y_train, dtype=float).reshape(-1, 1)
        y_test_labels = np.asarray(y_test).astype(int)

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

                y_hat = self.forward(x_batch)
                loss, dy_hat = mean_squared_error(y_hat, y_batch)
                self.backward(dy_hat)
                self.step(learning_rate)

                total_loss += float(loss)
                n_batches += 1

            train_acc = self.accuracy(x_train, y_train[:, 0].astype(int))
            test_acc = self.accuracy(x_test, y_test_labels)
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
