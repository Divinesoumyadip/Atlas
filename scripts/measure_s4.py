"""Section 4, deep learning, on 10,000 MNIST digits (run scripts/fetch_mnist.py first)."""

import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch

from atlas.deep import distributed, frameworks, models, representation, theory, tracking
from atlas.deep.data import load_mnist, shift
from record import ROOT, record


def main() -> None:
    torch.set_num_threads(2)
    x, y, xt, yt = load_mnist(ROOT / "data" / "mnist")
    out: dict[str, object] = {"train": len(x), "test": len(xt)}

    def trained(
        model: torch.nn.Module, epochs: int = 4, rows: int | None = None, **kw: object
    ) -> float:
        models.fit(model, x[:rows], y[:rows], epochs, **kw)  # type: ignore[arg-type]
        return models.accuracy(model, xt, yt)

    torch.manual_seed(0)
    base = models.mlp(28)
    out["mlp"] = trained(base, 6)
    norms: dict[str, object] = {}
    out["norms"] = norms
    for norm in ("batch", "layer"):
        torch.manual_seed(0)
        norms[norm] = trained(models.mlp(28, norm=norm), 6)
    reg = {}
    for name, drop, decay in (
        ("none", 0.0, 0.0),
        ("dropout", 0.5, 0.0),
        ("weight_decay", 0.0, 0.5),
    ):
        torch.manual_seed(0)
        model = models.mlp(28, 256, dropout=drop)
        test = trained(model, 25, rows=1000, weight_decay=decay)
        reg[name] = {"train": models.accuracy(model, x[:1000], y[:1000]), "test": test}
    out["regularisation_on_1000_images"] = reg
    for name, build in (
        ("resnet", models.resnet),
        ("rnn", lambda: models.Recurrent(28, "rnn")),
        ("lstm", lambda: models.Recurrent(28, "lstm")),
        ("gru", lambda: models.Recurrent(28, "gru")),
        ("vision_transformer", lambda: models.VisionTransformer(28, 7)),
        ("mixture_of_experts", lambda: models.MixtureOfExperts(28)),
        ("state_space", lambda: models.StateSpace(28)),
    ):
        torch.manual_seed(0)
        start = time.perf_counter()
        out[name] = {"accuracy": trained(build()), "seconds": time.perf_counter() - start}

    small = x[:1000]
    augmented = torch.cat([small] + [shift(small, 2, s) for s in range(3)])
    torch.manual_seed(0)
    plain, more = models.mlp(28), models.mlp(28)
    models.fit(plain, small, y[:1000], 24)
    models.fit(more, augmented, y[:1000].repeat(4), 6)
    out["augmentation_on_1000"] = {
        "plain": models.accuracy(plain, xt, yt),
        "shifted_copies_same_steps": models.accuracy(more, xt, yt),
    }

    low, high = y < 5, y >= 5
    torch.manual_seed(0)
    source = models.mlp(28)
    models.fit(source, x[low], y[low], 5)
    few_x, few_y = x[high][:100], y[high][:100] - 5
    moved, fresh = representation.transfer(source, 5), representation.transfer(models.mlp(28), 5)
    scratch = models.mlp(28)
    moved_to: dict[str, object] = {}
    out["transfer_100_images_of_new_digits"] = moved_to
    for name, model in (
        ("frozen_pretrained", moved),
        ("frozen_random", fresh),
        ("from_scratch", scratch),
    ):
        models.fit(model, few_x, few_y, 30)
        moved_to[name] = models.accuracy(model, xt[yt >= 5], yt[yt >= 5] - 5)

    precision: dict[str, object] = {}
    out["mixed_precision"] = precision
    for name, mixed in (("float32", False), ("bfloat16", True)):
        torch.manual_seed(0)
        model = models.mlp(28, 512)
        start = time.perf_counter()
        models.fit(model, x, y, 2, mixed=mixed)
        precision[name] = {
            "seconds": time.perf_counter() - start,
            "accuracy": models.accuracy(model, xt, yt),
        }

    for name, variational in (("autoencoder", False), ("vae", True)):
        torch.manual_seed(0)
        coder = representation.Autoencoder(28, variational=variational)
        history = representation.train_autoencoder(coder, x, 4)
        out[name] = {"error_first_epoch": history[0], "error_last_epoch": history[-1]}

    encoder = representation.contrastive(x, 6)
    probe = {}
    with torch.no_grad():
        features = {"raw_pixels": (x.flatten(1), xt.flatten(1)),
                    "self_supervised": (encoder(x), encoder(xt))}  # fmt: skip
    torch.manual_seed(1)
    random_net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(784, 128), torch.nn.ReLU(),
                                     torch.nn.Linear(128, 64))  # fmt: skip
    with torch.no_grad():
        features["untrained"] = (random_net(x), random_net(xt))
    for name, (a, b) in features.items():
        torch.manual_seed(0)
        head = torch.nn.Linear(a.shape[1], 10)
        models.fit(head, a[:200], y[:200], 60, lr=1e-2)
        probe[name] = models.accuracy(head, b, yt)
    out["linear_probe_200_labels"] = probe

    out["optimisation_steps_by_condition_number"] = {c: theory.gd_steps(c) for c in (1, 10, 100)}
    sizes, errors = [250, 500, 1000, 2000, 4000, 8000], []
    for n in sizes:
        torch.manual_seed(0)
        errors.append(1 - trained(models.mlp(28), rows=n, epochs=48_000 // n))
    out["scaling"] = {"sizes": sizes, "test_error": errors,
                      "exponent": theory.power_law(sizes, errors)[1]}  # fmt: skip
    gen = {}
    random_labels = torch.from_numpy(np.random.default_rng(0).integers(0, 10, 500))
    for name, labels in (("true_labels", y[:500]), ("random_labels", random_labels)):
        torch.manual_seed(0)
        model = models.mlp(28, 512)
        models.fit(model, x[:500], labels, 60)
        gen[name] = {"train": models.accuracy(model, x[:500], labels),
                     "test": models.accuracy(model, xt, yt)}  # fmt: skip
    out["generalisation"] = gen

    kernels = {}
    for width in (16, 256, 2048):
        drift = []
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            drift.append(theory.ntk(models.mlp(28, width), xt[:20])[0, 1] / width)
        kernels[width] = float(np.std(drift) / abs(np.mean(drift)))
    out["ntk_variation_across_seeds_by_width"] = kernels
    out["loss_along_random_direction"] = theory.landscape(base, xt, yt, [-1, -0.5, 0, 0.5, 1], 0)

    pruned = {}
    for share in (0.5, 0.9, 0.98):
        torch.manual_seed(0)
        model = models.mlp(28)
        models.fit(model, x, y, 6)
        models.prune(model, share)
        pruned[str(share)] = models.accuracy(model, xt, yt)
    out["accuracy_after_pruning"] = pruned

    with tempfile.TemporaryDirectory() as tmp:
        one = distributed.train(1, 10, Path(tmp) / "a.pt")
        two = distributed.train(2, 10, Path(tmp) / "b.pt")
    out["distributed_2_processes_max_weight_gap"] = max(
        float((one[k] - two[k]).abs().max()) for k in one
    )

    fx, fy = x[:2000].flatten(1).numpy(), y[:2000].numpy().astype(np.int64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        curves = {name: fn(fx, fy, 20, 0.1) for name, fn in (
            ("torch", frameworks.torch_losses), ("jax", frameworks.jax_losses),
            ("tensorflow", frameworks.tensorflow_losses))}  # fmt: skip
    out["frameworks"] = {
        "final_loss": {k: v[-1] for k, v in curves.items()},
        "largest_gap": max(
            abs(a - b) for k in curves for a, b in zip(curves[k], curves["torch"], strict=True)
        ),
    }
    out["runs_missing_provenance"] = {
        n: m
        for n, r in tracking.runs(ROOT / "results").items()
        if (m := tracking.missing_provenance(r))
    }
    record("s4", {"seed": 0, "data": "mnist 10k (npm mnist 1.1.0)"}, out)
    print(out)


if __name__ == "__main__":
    main()
