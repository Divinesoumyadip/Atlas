"""Reverse-mode automatic differentiation over NumPy arrays."""

from collections.abc import Callable

import numpy as np
from numpy.typing import ArrayLike, NDArray

Array = NDArray[np.float64]


def _unbroadcast(grad: Array, shape: tuple[int, ...]) -> Array:
    """Sum a gradient back to the shape of an input that NumPy broadcast."""
    while grad.ndim > len(shape):
        grad = grad.sum(axis=0)
    for axis, size in enumerate(shape):
        if size == 1 and grad.shape[axis] != 1:
            grad = grad.sum(axis=axis, keepdims=True)
    return grad


class Tensor:
    def __init__(
        self,
        data: ArrayLike,
        parents: tuple["Tensor", ...] = (),
        backward: Callable[[Array], tuple[Array, ...]] | None = None,
    ) -> None:
        self.data: Array = np.asarray(data, dtype=np.float64)
        self.grad: Array = np.zeros_like(self.data)
        self._parents = parents
        self._backward = backward

    def __add__(self, other: "Tensor") -> "Tensor":
        return Tensor(
            self.data + other.data,
            (self, other),
            lambda g: (_unbroadcast(g, self.data.shape), _unbroadcast(g, other.data.shape)),
        )

    def __mul__(self, other: "Tensor") -> "Tensor":
        return Tensor(
            self.data * other.data,
            (self, other),
            lambda g: (
                _unbroadcast(g * other.data, self.data.shape),
                _unbroadcast(g * self.data, other.data.shape),
            ),
        )

    def __matmul__(self, other: "Tensor") -> "Tensor":
        if self.data.ndim != 2 or other.data.ndim != 2:
            raise ValueError("matmul needs two 2-D tensors")
        return Tensor(
            self.data @ other.data,
            (self, other),
            lambda g: (g @ other.data.T, self.data.T @ g),
        )

    def relu(self) -> "Tensor":
        return Tensor(np.maximum(self.data, 0), (self,), lambda g: (g * (self.data > 0),))

    def tanh(self) -> "Tensor":
        out = np.tanh(self.data)
        return Tensor(out, (self,), lambda g: (g * (1 - out**2),))

    def sum(self) -> "Tensor":
        return Tensor(self.data.sum(), (self,), lambda g: (g * np.ones_like(self.data),))

    def cross_entropy(self, labels: NDArray[np.int64]) -> "Tensor":
        """Mean softmax cross-entropy of logits (rows) against class labels."""
        shifted = self.data - self.data.max(axis=1, keepdims=True)  # avoids overflow
        log_p = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
        rows = np.arange(len(labels))

        def backward(g: Array) -> tuple[Array, ...]:
            d = np.exp(log_p)
            d[rows, labels] -= 1
            return (g * d / len(labels),)

        return Tensor(-log_p[rows, labels].mean(), (self,), backward)

    def backward(self) -> None:
        if self.data.size != 1:
            raise ValueError("backward needs a single number to start from")
        order: list[Tensor] = []
        seen: set[int] = set()
        stack: list[tuple[Tensor, bool]] = [(self, False)]
        while stack:  # iterative, so deep graphs cannot overflow Python's stack
            node, ready = stack.pop()
            if ready:
                order.append(node)
            elif id(node) not in seen:
                seen.add(id(node))
                stack.append((node, True))
                stack += [(p, False) for p in node._parents]
        for node in order:
            if node._parents:
                node.grad = np.zeros_like(node.data)
        self.grad = np.ones_like(self.data)
        for node in reversed(order):
            if node._backward:
                for parent, g in zip(node._parents, node._backward(node.grad), strict=True):
                    parent.grad = parent.grad + g
