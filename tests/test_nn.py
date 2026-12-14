import numpy as np
import pytest

from atlas.maths.calculus import gradient_check
from atlas.nn.autograd import Tensor
from atlas.nn.mlp import forward, init_weights
from atlas.nn.optim import SGD, Optimizer
from measure_p3 import OPTIMIZERS, data, train_numpy, train_torch


def test_every_operation_matches_a_numerical_gradient() -> None:
    other = np.arange(6.0).reshape(3, 2) / 7
    bias = np.array([0.3, -0.2])
    labels = np.array([0, 1])

    def run(flat: np.ndarray) -> tuple[Tensor, Tensor]:
        a = Tensor(flat.reshape(2, 3))
        hidden = (a @ Tensor(other) + Tensor(bias)).tanh()
        return a, (hidden * hidden + hidden).relu().cross_entropy(labels) + (a * a).sum()

    def grad(flat: np.ndarray) -> np.ndarray:
        a, loss = run(flat)
        loss.backward()
        return a.grad.ravel()

    point = np.random.default_rng(0).normal(size=6)
    assert gradient_check(lambda f: float(run(f)[1].data), grad, point) < 1e-7


def test_a_reused_tensor_adds_its_gradients() -> None:
    x = Tensor(3.0)
    y = x * x + x
    y.backward()
    assert x.grad == 7
    y.backward()  # like PyTorch, leaf gradients add up until they are zeroed
    assert x.grad == 14


def test_deep_graphs_do_not_overflow() -> None:
    x = Tensor(1.0)
    y = x
    for _ in range(5000):
        y = y + x
    y.backward()
    assert x.grad == 5001


@pytest.mark.parametrize("name", list(OPTIMIZERS))
def test_training_matches_pytorch_step_for_step(name: str) -> None:
    x, _, y, _ = data(0)
    x, y = x[:128], y[:128]
    weights = init_weights([64, 16, 10], 0)
    ours, our_weights = train_numpy(name, weights, x, y, 0)
    theirs, their_weights = train_torch(name, weights, x, y, 0)
    np.testing.assert_allclose(ours, theirs, rtol=1e-9)
    for a, b in zip(our_weights, their_weights, strict=True):
        np.testing.assert_allclose(a, b, atol=1e-9)
    assert ours[-1] < ours[0]


def test_bad_input() -> None:
    with pytest.raises(ValueError):
        init_weights([3], 0)
    with pytest.raises(ValueError):
        SGD([], 0.1)
    with pytest.raises(ValueError):
        Tensor([1.0]) @ Tensor([1.0])
    with pytest.raises(ValueError):
        Tensor([1.0, 2.0]).backward()
    with pytest.raises(NotImplementedError):
        Optimizer([Tensor(1.0)], 0.1).step()
    assert (
        len(forward([Tensor(w) for w in init_weights([2, 3], 0)], Tensor([[1.0, 2.0]])).data) == 1
    )
