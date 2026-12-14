"""Read a picture of typed or computer-drawn working: split into characters, classify each.

Trained on font renderings only. It has never seen real handwriting and will not read
joined-up or touching characters.
"""

from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, ImageDraw, ImageFont
from torch import nn

CHARS = "0123456789x+-=()/"
SIDE = 32
Gray = NDArray[np.float32]  # 0 is paper, 1 is ink

FONT_DIR = Path("/usr/share/fonts")
TRAIN_FONTS = (
    "DejaVuSans",
    "DejaVuSerif",
    "Carlito-Regular",
    "Caladea-Regular",
    "CrimsonText-Regular",
    "FiraSans-Regular",
    "Cardo-Regular",
    "AnonymousPro-Regular",
)
TEST_FONTS = ("ComicRelief-Regular", "DejaVuSansMono")


def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    found = sorted(FONT_DIR.rglob(f"{name}.ttf"))
    if not found:
        raise FileNotFoundError(f"font {name} is not installed")
    return ImageFont.truetype(str(found[0]), size)


def render(lines: list[str], face: str, size: int = 40, noise: float = 0.0, seed: int = 0) -> Gray:
    """Black text on white, with spacing so characters do not touch."""
    f = font(face, size)
    width = max(sum(int(f.getlength(c)) + size // 4 for c in line) for line in lines) + 2 * size
    image = Image.new("L", (width, len(lines) * size * 2 + size), 255)
    draw = ImageDraw.Draw(image)
    for row, line in enumerate(lines):
        x = float(size)
        for c in line:
            draw.text((x, size + row * size * 2), c, font=f, fill=0)
            x += f.getlength(c) + size // 4
    ink = 1 - np.asarray(image, dtype=np.float32) / 255
    if noise:
        ink = ink + np.random.default_rng(seed).normal(0, noise, ink.shape).astype(np.float32)
    return np.clip(ink, 0, 1).astype(np.float32)


def _runs(mask: NDArray[np.bool_], gap: int = 0) -> list[tuple[int, int]]:
    """Start and end of each run of True, merging runs closer than `gap`."""
    edges = np.flatnonzero(np.diff(np.concatenate([[0], mask.astype(int), [0]])))
    runs: list[tuple[int, int]] = []
    for start, end in zip(edges[::2], edges[1::2], strict=True):
        if runs and start - runs[-1][1] <= gap:
            runs[-1] = runs[-1][0], int(end)
        else:
            runs.append((int(start), int(end)))
    return runs


def segment(image: Gray) -> list[list[Gray]]:
    # astype below keeps every tile float32
    """Lines of character tiles, framed by the line's baseline and digit height.

    Framing by all the ink would make a digit look different on a line with brackets.
    """
    ink = image > 0.5
    out = []
    # Gaps between lines are much taller than the gap inside "=".
    for top, bottom in _runs(ink.sum(axis=1) > 0, gap=18):
        band = image[top:bottom]
        columns = _runs((band > 0.5).sum(axis=0) > 0)
        boxes = []
        for left, right in columns:
            rows = np.flatnonzero((band[:, left:right] > 0.5).any(axis=1))
            boxes.append((int(rows[0]), int(rows[-1]) + 1))
        height = float(np.percentile([b - t for t, b in boxes], 75))
        baseline = float(np.median([b for t, b in boxes if b - t > 0.6 * height]))
        start, size = round(baseline - 1.35 * height), round(1.8 * height)
        tiles = []
        for left, right in columns:
            glyph = band[:, left:right]
            canvas = np.zeros((size, max(size, right - left)), dtype=np.float32)
            offset = (canvas.shape[1] - glyph.shape[1]) // 2
            source = slice(max(start, 0), min(start + size, len(band)))
            canvas[source.start - start : source.stop - start, offset : offset + right - left] = (
                glyph[source]
            )
            small = Image.fromarray((canvas * 255).astype(np.uint8)).resize((SIDE, SIDE))
            tiles.append((np.asarray(small, dtype=np.float32) / 255).astype(np.float32))
        out.append(tiles)
    return out


def network() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 8 * 8, 64), nn.ReLU(), nn.Linear(64, len(CHARS)),
    )  # fmt: skip


def training_tiles(per_font: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Random lines in the training fonts, with size and noise changes as augmentation."""
    rng = np.random.default_rng(seed)
    tiles, labels = [], []
    for face in TRAIN_FONTS:
        done = 0
        while done < per_font:
            text = "".join(rng.choice(list(CHARS), 10))
            text = "x=" + text  # equations nearly always have an x and an equals sign
            image = render(
                [text],
                face,
                int(rng.integers(30, 52)),
                float(rng.uniform(0, 0.08)),
                int(rng.integers(1 << 30)),
            )
            found = segment(np.where(image < 0.2, 0, image).astype(np.float32))
            if len(found) == 1 and len(found[0]) == len(text):
                tiles += found[0]
                labels += [CHARS.index(c) for c in text]
                done += len(text)
    return torch.from_numpy(np.stack(tiles))[:, None], torch.tensor(labels)


def train(per_font: int = 1500, epochs: int = 6, seed: int = 0) -> nn.Sequential:
    torch.manual_seed(seed)
    x, y = training_tiles(per_font, seed)
    model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    for _ in range(epochs):
        for batch in torch.randperm(len(x)).split(64):
            optimizer.zero_grad()
            nn.functional.cross_entropy(model(x[batch]), y[batch]).backward()
            optimizer.step()
    return model.eval()


@torch.no_grad()
def read(model: nn.Sequential, image: Gray) -> list[str]:
    clean = np.where(image < 0.2, 0, image).astype(np.float32)
    lines = []
    for tiles in segment(clean):
        if tiles:
            found = model(torch.from_numpy(np.stack(tiles))[:, None]).argmax(dim=1)
            lines.append("".join(CHARS[int(i)] for i in found))
    return lines
