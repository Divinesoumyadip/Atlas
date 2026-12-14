"""The same softmax regression, step for step, in PyTorch, JAX and TensorFlow."""

from typing import Any

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]


def torch_losses(x: Array, y: NDArray[np.int64], steps: int, lr: float) -> list[float]:
    import torch

    w = torch.zeros(x.shape[1], 10, requires_grad=True)
    out = []
    for _ in range(steps):
        loss = torch.nn.functional.cross_entropy(torch.from_numpy(x) @ w, torch.from_numpy(y))
        loss.backward()
        with torch.no_grad():
            assert w.grad is not None
            w -= lr * w.grad
            w.grad = None
        out.append(float(loss.detach()))
    return out


def jax_losses(x: Array, y: NDArray[np.int64], steps: int, lr: float) -> list[float]:
    import jax
    import jax.numpy as jnp

    def loss_of(w: Any) -> Any:
        logp = jax.nn.log_softmax(jnp.asarray(x) @ w)
        return -logp[jnp.arange(len(y)), jnp.asarray(y)].mean()

    step = jax.jit(jax.value_and_grad(loss_of))
    w, out = jnp.zeros((x.shape[1], 10)), []
    for _ in range(steps):
        loss, grad = step(w)
        w = w - lr * grad
        out.append(float(loss))
    return out


def tensorflow_losses(x: Array, y: NDArray[np.int64], steps: int, lr: float) -> list[float]:
    import tensorflow as tf

    w, out = tf.Variable(tf.zeros((x.shape[1], 10))), []
    for _ in range(steps):
        with tf.GradientTape() as tape:
            losses = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=y, logits=x @ w)
            loss = tf.reduce_mean(losses)
        w.assign_sub(lr * tape.gradient(loss, w))
        out.append(float(loss))
    return out
