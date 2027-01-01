"""Multilayer perceptron with manual backpropagation and the Adam optimizer."""
from __future__ import annotations

import math

import numpy as np


class MLP:
    """ReLU network with a linear output; all weights live in one flat vector."""

    def __init__(self, sizes: tuple[int, ...], rng: np.random.Generator):
        self.sizes = tuple(sizes)
        shapes = list(zip(self.sizes[:-1], self.sizes[1:]))
        self.params = np.zeros(sum(i * o + o for i, o in shapes), dtype=np.float32)
        self.grads = np.zeros_like(self.params)
        self.layers = self._views(self.params)
        self._grad_layers = self._views(self.grads)

        for index, (weights, _) in enumerate(self.layers):
            last = index == len(self.layers) - 1
            # He initialization; small output weights keep initial Q near zero.
            scale = 0.01 if last else np.sqrt(2.0 / weights.shape[0])
            weights[...] = rng.normal(0.0, scale, weights.shape)

    def _views(self, flat):
        views, start = [], 0
        for n_in, n_out in zip(self.sizes[:-1], self.sizes[1:]):
            middle = start + n_in * n_out
            stop = middle + n_out
            views.append((flat[start:middle].reshape(n_in, n_out), flat[middle:stop]))
            start = stop
        return views

    def forward(self, x: np.ndarray) -> np.ndarray:
        return self._activations(x)[-1]

    def _activations(self, x):
        outputs = [x]
        for index, (weights, bias) in enumerate(self.layers):
            x = x @ weights
            x += bias
            if index < len(self.layers) - 1:
                np.maximum(x, 0.0, out=x)
            outputs.append(x)
        return outputs

    def backward(self, activations, output_grad: np.ndarray) -> np.ndarray:
        """Fill and return ``grads`` given d(loss)/d(output)."""
        delta = output_grad
        for index in range(len(self.layers) - 1, -1, -1):
            grad_w, grad_b = self._grad_layers[index]
            np.matmul(activations[index].T, delta, out=grad_w)
            delta.sum(axis=0, out=grad_b)
            if index > 0:
                delta = delta @ self.layers[index][0].T
                delta *= activations[index] > 0
        return self.grads

    def regression_step(self, x, actions, targets):
        """Huber loss (delta=1) on the chosen actions. Returns (loss, q, grads)."""
        activations = self._activations(x)
        rows = np.arange(len(actions))
        q = activations[-1][rows, actions]
        error = q - targets
        absolute = np.abs(error)
        loss = np.where(absolute <= 1.0, 0.5 * error**2, absolute - 0.5).mean()
        output_grad = np.zeros_like(activations[-1])
        output_grad[rows, actions] = np.clip(error, -1.0, 1.0) / len(actions)
        return float(loss), q, self.backward(activations, output_grad)


class Adam:
    _BLOCK = 16_384

    def __init__(self, size: int, lr: float, max_grad_norm: float,
                 beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        self.lr, self.max_grad_norm = lr, max_grad_norm
        self.beta1, self.beta2, self.eps = beta1, beta2, eps
        self.m = np.zeros(size, dtype=np.float32)
        self.v = np.zeros(size, dtype=np.float32)
        self._scratch = np.empty(self._BLOCK, dtype=np.float32)
        self.t = 0

    def step(self, params: np.ndarray, grads: np.ndarray) -> float:
        """Update ``params`` in place; returns the gradient norm before clipping."""
        norm = float(np.sqrt(np.dot(grads, grads)))
        if norm > self.max_grad_norm:
            grads *= self.max_grad_norm / norm

        self.t += 1
        # Python float: a NumPy float64 would force slow double precision below.
        rate = self.lr * math.sqrt(1.0 - self.beta2**self.t) / (1.0 - self.beta1**self.t)

        # Cache-sized blocks and preallocated scratch: several times faster than
        # whole-vector expressions, with identical results.
        for start in range(0, params.size, self._BLOCK):
            block = slice(start, start + self._BLOCK)
            grad, m, v = grads[block], self.m[block], self.v[block]
            scratch = self._scratch[:grad.size]

            m *= self.beta1
            np.multiply(grad, 1.0 - self.beta1, out=scratch)
            m += scratch

            v *= self.beta2
            np.square(grad, out=scratch)
            scratch *= 1.0 - self.beta2
            v += scratch

            np.sqrt(v, out=scratch)
            scratch += self.eps
            np.divide(m, scratch, out=scratch)
            scratch *= rate
            params[block] -= scratch
        return norm

    def state_dict(self) -> dict:
        return {"m": self.m.copy(), "v": self.v.copy(), "t": self.t}

    def load_state_dict(self, state: dict) -> None:
        self.m[...] = state["m"]
        self.v[...] = state["v"]
        self.t = state["t"]
