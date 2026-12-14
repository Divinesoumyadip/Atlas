"""Small vision tasks on drawings we generate ourselves, so the truth is known exactly."""

import numpy as np
import torch
from torch import Tensor, nn

from atlas.checker import ocr


def pages(n: int, seed: int, side: int = 32) -> tuple[Tensor, Tensor, Tensor]:
    """A noisy image with one bright rectangle: the image, its mask and its box (cx, cy, w, h)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.1, 0.1, (n, 1, side, side)).astype(np.float32)
    mask = np.zeros_like(x)
    boxes = np.zeros((n, 4), np.float32)
    for i in range(n):
        w, h = rng.integers(5, 14, 2)
        left, top = rng.integers(0, side - w), rng.integers(0, side - h)
        x[i, 0, top : top + h, left : left + w] += 0.6
        mask[i, 0, top : top + h, left : left + w] = 1
        boxes[i] = (left + w / 2, top + h / 2, w, h)
    return torch.from_numpy(x), torch.from_numpy(mask), torch.from_numpy(boxes / side)


def _train(
    model: nn.Module, x: Tensor, y: Tensor, loss: object, steps: int, lr: float = 3e-3
) -> None:
    opt = torch.optim.Adam(model.parameters(), lr)
    for _ in range(steps):
        rows = torch.randint(len(x), (32,))
        opt.zero_grad()
        loss(model(x[rows]), y[rows]).backward()  # type: ignore[operator]
        opt.step()


def segment_experiment(steps: int, seed: int = 0) -> float:
    """Intersection over union of ink masks found on unseen images."""
    torch.manual_seed(seed)
    x, mask, _ = pages(1000, seed)
    xt, truth, _ = pages(200, seed + 1)
    model = nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(8, 1, 1),
    )
    _train(model, x, mask, nn.functional.binary_cross_entropy_with_logits, steps)
    with torch.no_grad():
        found = model(xt) > 0
    wanted = truth > 0.5
    return float((found & wanted).sum() / (found | wanted).sum())


def iou(a: Tensor, b: Tensor) -> Tensor:
    low = torch.maximum(a[:, :2] - a[:, 2:] / 2, b[:, :2] - b[:, 2:] / 2)
    high = torch.minimum(a[:, :2] + a[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2)
    inter = (high - low).clamp(min=0).prod(1)
    return inter / (a[:, 2:].prod(1) + b[:, 2:].prod(1) - inter)


def detect_experiment(steps: int, seed: int = 0, cells: int = 4) -> float:
    """YOLO's idea: each grid cell says 'is a centre here?' and where the box is.

    Returns the share of unseen images whose top box overlaps the truth by at least half.
    """
    torch.manual_seed(seed)
    x, _, boxes = pages(2000, seed)
    xt, _, truth = pages(300, seed + 1)
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(16, 32, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(32, 32, 3, 2, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(32 * 16, 128),
        nn.ReLU(),
        nn.Linear(128, cells * cells * 5),
    )

    def loss(out: Tensor, box: Tensor) -> Tensor:
        out = out.view(-1, cells * cells, 5)
        cell = (box[:, 1] * cells).long() * cells + (box[:, 0] * cells).long()
        rows = torch.arange(len(box))
        present = nn.functional.cross_entropy(out[:, :, 0], cell)
        shape = torch.sigmoid(out[rows, cell, 1:])
        offset = box[:, :2] * cells % 1
        return present + 5 * ((shape - torch.cat([offset, box[:, 2:]], 1)) ** 2).mean() * 4

    _train(model, x, boxes, loss, steps)
    with torch.no_grad():
        out = model(xt).view(-1, cells * cells, 5)
    cell = out[:, :, 0].argmax(1)
    shape = torch.sigmoid(out[torch.arange(len(xt)), cell, 1:])
    corner = torch.stack([cell % cells, cell // cells], 1)
    found = torch.cat([(corner + shape[:, :2]) / cells, shape[:, 2:]], 1)
    return float((iou(found, truth) >= 0.5).float().mean())


def keypoint_experiment(steps: int, seed: int = 0) -> float:
    """Pose in its simplest form: predict where two corners of the shape are (error in pixels)."""
    torch.manual_seed(seed)
    x, _, boxes = pages(2000, seed)
    xt, _, truth = pages(300, seed + 1)

    def corners(b: Tensor) -> Tensor:
        return torch.cat([b[:, :2] - b[:, 2:] / 2, b[:, :2] + b[:, 2:] / 2], 1)

    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, 2, 1),
        nn.ReLU(),
        nn.Conv2d(16, 16, 3, 2, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(16 * 64, 64),
        nn.ReLU(),
        nn.Linear(64, 4),
    )
    _train(model, x, corners(boxes), nn.functional.mse_loss, steps)
    with torch.no_grad():
        return float((model(xt) - corners(truth)).abs().mean() * x.shape[-1])


def track(detections: list[list[tuple[float, float]]], gate: float = 6.0) -> list[list[int]]:
    """Give each detection a track id: nearest predicted position (constant velocity)."""
    tracks: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    out, fresh = [], 0
    for frame in detections:
        ids = [-1] * len(frame)
        pairs = sorted(
            (float(np.linalg.norm(np.array(p) - (pos + vel))), i, t)
            for i, p in enumerate(frame)
            for t, (pos, vel) in tracks.items()
        )
        taken: set[int] = set()
        for distance, i, t in pairs:
            if distance <= gate and ids[i] < 0 and t not in taken:
                ids[i] = t
                taken.add(t)
        seen = {}
        for i, p in enumerate(frame):
            point = np.array(p, dtype=float)
            if ids[i] < 0:
                ids[i], fresh = fresh, fresh + 1
                seen[ids[i]] = (point, np.zeros(2))
            else:
                seen[ids[i]] = (point, point - tracks[ids[i]][0])
        tracks = seen
        out.append(ids)
    return out


def clips(n: int, seed: int, frames: int = 6, side: int = 16) -> tuple[Tensor, Tensor]:
    """A dot moving left, right, up or down: only the order of frames says which."""
    rng = np.random.default_rng(seed)
    x = np.zeros((n, frames, side, side), np.float32)
    y = rng.integers(0, 4, n)
    steps = np.array([(0, -1), (0, 1), (-1, 0), (1, 0)])
    for i in range(n):
        start = rng.integers(5, side - 5, 2)
        for t in range(frames):
            r, c = start + (t - frames // 2) * steps[y[i]]
            x[i, t, np.clip(r, 0, side - 1), np.clip(c, 0, side - 1)] = 1
    return torch.from_numpy(x), torch.from_numpy(y)


def video_experiment(steps: int, seed: int = 0) -> dict[str, float]:
    x, y = clips(1500, seed)
    xt, yt = clips(300, seed + 1)
    out = {}
    for name, order in (("frames_in_order", True), ("frames_averaged", False)):
        torch.manual_seed(seed)
        a, b = (x, xt) if order else (x.mean(1, keepdim=True), xt.mean(1, keepdim=True))
        model = nn.Sequential(
            nn.Conv2d(a.shape[1], 16, 5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(16 * 64, 4),
        )
        _train(model, a, y, nn.functional.cross_entropy, steps)
        with torch.no_grad():
            out[name] = float((model(b).argmax(1) == yt).float().mean())
    return out


def image_text_experiment(steps: int, seed: int = 0) -> float:
    """CLIP's idea: match pictures of digits with their names. Returns retrieval accuracy."""
    torch.manual_seed(seed)
    fonts = ocr.TRAIN_FONTS[:4]
    images, labels = [], []
    for i in range(400):
        digit = i % 10
        tiles = ocr.segment(ocr.render([str(digit)], fonts[i // 10 % len(fonts)]))
        images.append(tiles[0][0])
        labels.append(digit)
    x = torch.from_numpy(np.stack(images))[:, None]
    x = x + 0.05 * torch.randn_like(x)
    y = torch.tensor(labels)
    look = nn.Sequential(nn.Flatten(), nn.Linear(x[0].numel(), 64), nn.ReLU(), nn.Linear(64, 32))
    read = nn.Embedding(10, 32)
    opt = torch.optim.Adam([*look.parameters(), *read.parameters()], 3e-3)
    for _ in range(steps):
        rows = torch.randint(300, (64,))
        scores = nn.functional.normalize(look(x[rows])) @ nn.functional.normalize(read.weight).T
        opt.zero_grad()
        nn.functional.cross_entropy(scores * 10, y[rows]).backward()
        opt.step()
    with torch.no_grad():
        scores = nn.functional.normalize(look(x[300:])) @ nn.functional.normalize(read.weight).T
    return float((scores.argmax(1) == y[300:]).float().mean())


def diffusion_experiment(data: Tensor, steps: int, seed: int = 0, noise_steps: int = 50) -> Tensor:
    """DDPM on small flat images: learn the noise, then start from noise and remove it."""
    torch.manual_seed(seed)
    beta = torch.linspace(1e-3, 0.2, noise_steps)
    keep = torch.cumprod(1 - beta, 0)
    size = data.shape[1]
    model = nn.Sequential(
        nn.Linear(size + 1, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(), nn.Linear(256, size)
    )
    opt = torch.optim.Adam(model.parameters(), 2e-3)
    for _ in range(steps):
        clean = data[torch.randint(len(data), (128,))] * 2 - 1
        t = torch.randint(noise_steps, (128,))
        noise = torch.randn_like(clean)
        noisy = keep[t, None].sqrt() * clean + (1 - keep[t, None]).sqrt() * noise
        opt.zero_grad()
        ((model(torch.cat([noisy, t[:, None] / noise_steps], 1)) - noise) ** 2).mean().backward()
        opt.step()
    x = torch.randn(64, size)
    with torch.no_grad():
        for k in range(noise_steps - 1, -1, -1):
            stamp = torch.full((64, 1), k / noise_steps)
            guess = model(torch.cat([x, stamp], 1))
            x = (x - beta[k] / (1 - keep[k]).sqrt() * guess) / (1 - beta[k]).sqrt()
            if k:
                x = x + beta[k].sqrt() * torch.randn_like(x)
    return ((x + 1) / 2).clamp(0, 1)


def rays(angle: float, side: int) -> tuple[Tensor, Tensor]:
    """An orthographic camera circling the origin."""
    u = torch.linspace(-1, 1, side)
    v, h = torch.meshgrid(u, u, indexing="ij")
    c, s = float(np.cos(angle)), float(np.sin(angle))
    right, forward = torch.tensor([c, 0.0, -s]), torch.tensor([s, 0.0, c])
    origin = h.reshape(-1, 1) * right + v.reshape(-1, 1) * torch.tensor([0.0, 1.0, 0.0])
    return origin - 1.5 * forward, forward.expand(side * side, 3)


def scene(points: Tensor) -> Tensor:
    """The truth: two solid balls of different brightness. Returns (density, brightness)."""
    a = (points - torch.tensor([0.4, 0.0, 0.0])).norm(dim=-1) < 0.35
    b = (points - torch.tensor([-0.4, 0.1, 0.2])).norm(dim=-1) < 0.3
    return torch.stack([(a | b).float() * 20, a.float() * 1.0 + b.float() * 0.4], -1)


def render_volume(field: object, angle: float, side: int, samples: int = 32) -> Tensor:
    origin, direction = rays(angle, side)
    depth = torch.linspace(0, 3, samples)
    points = origin[:, None] + direction[:, None] * depth[None, :, None]
    out = field(points)  # type: ignore[operator]
    alpha = 1 - torch.exp(-out[..., 0] * 3 / samples)
    through = torch.cumprod(torch.cat([torch.ones(len(alpha), 1), 1 - alpha + 1e-10], 1), 1)[:, :-1]
    image: Tensor = (alpha * through * out[..., 1]).sum(1).view(side, side)
    return image


class Radiance(nn.Module):
    """NeRF without view-dependent colour: position in, density and brightness out."""

    def __init__(self, octaves: int = 2) -> None:
        super().__init__()
        self.freq = 2.0 ** torch.arange(octaves) * torch.pi / 2
        self.net = nn.Sequential(
            nn.Linear(3 + 6 * octaves, 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 2),
        )

    def forward(self, p: Tensor) -> Tensor:
        angles = (p[..., None] * self.freq).flatten(-2)
        out: Tensor = self.net(torch.cat([p, angles.sin(), angles.cos()], -1))
        # Empty outside the unit ball; otherwise density hides where only one view looks.
        inside = (p.norm(dim=-1) < 1).float()
        density = nn.functional.softplus(out[..., 0]) * 5 * inside
        return torch.stack([density, out[..., 1].sigmoid()], -1)


def nerf_experiment(steps: int, seed: int = 0, side: int = 24) -> float:
    """Fit from eight views, then compare a view never seen. Returns PSNR in decibels."""
    torch.manual_seed(seed)
    angles = [2 * np.pi * i / 8 for i in range(8)]
    views = [render_volume(scene, a, side) for a in angles]
    field = Radiance()
    opt = torch.optim.Adam(field.parameters(), 5e-3)
    for step in range(steps):
        i = step % 8
        opt.zero_grad()
        ((render_volume(field, angles[i], side) - views[i]) ** 2).mean().backward()
        opt.step()
    with torch.no_grad():
        new = np.pi / 8
        error = ((render_volume(field, new, side) - render_volume(scene, new, side)) ** 2).mean()
    return float(-10 * torch.log10(error))
