"""Spectrograms, computer voices and a toy recogniser for spoken numbers.

The recogniser only ever hears espeak voices. It is not fit for a child's voice.
"""

import io
import subprocess
import wave

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def synthesise(
    text: str, voice: str = "en", speed: int = 150, pitch: int = 50
) -> tuple[Array, int]:
    """Audio samples in [-1, 1] and the sample rate, from espeak-ng."""
    if not voice.replace("-", "").replace("+", "").isalnum():
        raise ValueError("unknown voice")
    out = subprocess.run(
        ["espeak-ng", "--stdin", "--stdout", "-v", voice, "-s", str(speed), "-p", str(pitch)],
        input=f"{text}\n".encode(), capture_output=True, timeout=20, check=True,
    ).stdout  # fmt: skip
    with wave.open(io.BytesIO(out)) as handle:
        rate = handle.getframerate()
        samples = np.frombuffer(handle.readframes(10_000_000), dtype=np.int16)
    return samples / 32768.0, rate


def log_mel(samples: Array, rate: int, bands: int = 32, frames: int = 24) -> Array:
    """Log-mel spectrogram, silence trimmed and stretched to a fixed number of frames."""
    loud = np.flatnonzero(np.abs(samples) > 0.02)
    if not loud.size:
        raise ValueError("the recording is silent")
    x = samples[loud[0] : loud[-1] + 1]
    size, hop = 512, 256
    x = np.pad(x, (0, max(0, size - len(x))))
    windows = np.lib.stride_tricks.sliding_window_view(x, size)[::hop] * np.hanning(size)
    power = np.abs(np.fft.rfft(windows, axis=1)) ** 2
    low, high = (2595 * np.log10(1 + f / 700) for f in (50, rate / 2))
    edges = 700 * (10 ** (np.linspace(low, high, bands + 2) / 2595) - 1)
    hz = np.linspace(0, rate / 2, size // 2 + 1)
    bank = np.array(
        [np.clip(np.minimum((hz - a) / (b - a), (c - hz) / (c - b)), 0, None)
         for a, b, c in zip(edges, edges[1:], edges[2:], strict=False)]
    )  # fmt: skip
    spec = np.log(power @ bank.T + 1e-8)
    at = np.linspace(0, len(spec) - 1, frames)
    fixed = np.stack([np.interp(at, np.arange(len(spec)), spec[:, b]) for b in range(bands)], 1)
    return np.asarray(fixed - fixed.mean(), dtype=np.float64)
