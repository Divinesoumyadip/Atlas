import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch
from sklearn.datasets import load_digits

from atlas.deep import distributed, frameworks, models, representation, theory, tracking
from atlas.deep.data import load_mnist, shift


@pytest.fixture(scope="module")
def digits() -> tuple[torch.Tensor, torch.Tensor]:
    d = load_digits()
    return torch.tensor(d.images[:600, None] / 16, dtype=torch.float32), torch.tensor(
        d.target[:600]
    )


def test_loader_and_augmentation(tmp_path: Path) -> None:
    for i in range(10):
        (tmp_path / f"{i}.json").write_text(json.dumps({"data": [i / 10] * 1568}))
    x, y, xt, yt = load_mnist(tmp_path)
    assert x.shape == (16, 1, 28, 28) and len(xt) == len(yt) == 4
    assert torch.allclose(x[:, 0, 0, 0], y.float() / 10)
    moved = shift(x, 2, 0)
    assert moved.shape == x.shape and moved.sum() < x.sum()


@pytest.mark.parametrize(
    "build",
    [
        lambda: models.mlp(8),
        lambda: models.mlp(8, norm="batch"),
        lambda: models.mlp(8, norm="layer", dropout=0.2),
        lambda: models.resnet(8),
        lambda: models.Recurrent(8, "rnn"),
        lambda: models.Recurrent(8, "lstm"),
        lambda: models.Recurrent(8, "gru"),
        lambda: models.VisionTransformer(8, 2),
        lambda: models.MixtureOfExperts(8),
        lambda: models.StateSpace(8),
    ],
)
def test_every_architecture_learns(
    build: object, digits: tuple[torch.Tensor, torch.Tensor]
) -> None:
    x, y = digits
    torch.manual_seed(0)
    model = build()  # type: ignore[operator]
    history = models.fit(model, x, y, 4, lr=5e-3)
    assert history[-1] < history[0] * 0.8


def test_mixed_precision_pruning_and_gates(digits: tuple[torch.Tensor, torch.Tensor]) -> None:
    x, y = digits
    torch.manual_seed(0)
    model = models.mlp(8)
    models.fit(model, x, y, 8, mixed=True)
    assert models.accuracy(model, x, y) > 0.8
    assert models.prune(model, 0.5) == pytest.approx(0.5, abs=0.01)
    assert (models.MixtureOfExperts(8).gates(x[:5]) > 0).sum(1).tolist() == [2] * 5
    for bad in (lambda: models.mlp(8, norm="x"), lambda: models.prune(model, 1)):
        with pytest.raises(ValueError):
            bad()


def test_representations(digits: tuple[torch.Tensor, torch.Tensor]) -> None:
    x, _ = digits
    for variational in (False, True):
        torch.manual_seed(0)
        coder = representation.Autoencoder(8, variational=variational)
        history = representation.train_autoencoder(coder, x, 4)
        assert history[-1] < history[0]
        coder.eval()
        assert coder(x[:2])[0].shape == x[:2].shape
    same = torch.eye(4)
    assert representation.info_nce(same, same) < representation.info_nce(same, same.roll(1, 0))
    assert representation.contrastive(x[:128], 1)(x[:2]).shape == (2, 64)
    source = models.mlp(8)
    moved = representation.transfer(source, 5)
    assert moved(x[:2]).shape == (2, 5)
    assert sum(p.requires_grad for p in moved.parameters()) == 2


def test_theory(digits: tuple[torch.Tensor, torch.Tensor]) -> None:
    x, y = digits
    assert theory.gd_steps(1) == 1 and theory.gd_steps(100) > 5 * theory.gd_steps(10)
    assert theory.power_law([1, 4, 16], [8, 4, 2])[1] == pytest.approx(-0.5)
    model = models.mlp(8, 16)
    kernel = theory.ntk(model, x[:5])
    assert np.allclose(kernel, kernel.T) and np.linalg.eigvalsh(kernel).min() > -1e-6
    before = [p.clone() for p in model.parameters()]
    losses = theory.landscape(model, x, y, [0, 3], 0)
    assert losses[0] != losses[1]
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    with pytest.raises(ValueError):
        theory.gd_steps(0.5)


def test_two_processes_match_one(tmp_path: Path) -> None:
    one = distributed.train(1, 5, tmp_path / "a.pt")
    two = distributed.train(2, 5, tmp_path / "b.pt")
    for key in one:
        torch.testing.assert_close(one[key], two[key])


def test_three_frameworks_agree(digits: tuple[torch.Tensor, torch.Tensor]) -> None:
    x, y = digits
    fx, fy = x.flatten(1).numpy(), y.numpy().astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # third-party import noise
        curves = [f(fx, fy, 5, 0.5) for f in (frameworks.torch_losses, frameworks.jax_losses,
                                             frameworks.tensorflow_losses)]  # fmt: skip
    assert np.allclose(curves[0], curves[1], atol=1e-5)
    assert np.allclose(curves[0], curves[2], atol=1e-5)


def test_tracking(tmp_path: Path) -> None:
    run = {
        "config": {},
        "code_revision": "a",
        "versions": {},
        "metrics": {"a": {"b": 1}, "ok": True},
    }
    (tmp_path / "r.json").write_text(json.dumps(run))
    found = tracking.runs(tmp_path)["r"]
    assert tracking.missing_provenance(found) == [] and tracking.missing_provenance({}) != []
    assert tracking.compare(found, {"metrics": {"a": {"b": 2}}}) == {"a.b": (1.0, 2.0)}
