"""Sound: who is speaking (computer voices only) and short generated tunes for feedback."""

import io
import wave

import numpy as np
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression

from atlas.media.speech import log_mel, synthesise

WORDS = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "check",
    "line",
    "wrong",
    "right",
]


def speaker_experiment(voices: list[str]) -> float:
    """Train on half the words, name the voice on the other half."""

    def rows(words: list[str]) -> tuple[NDArray[np.float64], list[str]]:
        x, y = [], []
        for voice in voices:
            for word in words:
                for speed in (140, 170):
                    samples, rate = synthesise(word, voice, speed, 50)
                    x.append(log_mel(samples, rate).mean(axis=1))  # the voice's average colour
                    y.append(voice)
        return np.array(x), y

    x, y = rows(WORDS[::2])
    xt, yt = rows(WORDS[1::2])
    return float(LogisticRegression(max_iter=5000).fit(x, y).score(xt, yt))


SCALE = (261.63, 293.66, 329.63, 392.0, 440.0)  # C major pentatonic


def melody(notes: int, seed: int) -> list[int]:
    """A Markov chain that mostly steps to a neighbouring note and ends on the home note."""
    if notes < 2:
        raise ValueError("a tune needs at least two notes")
    rng = np.random.default_rng(seed)
    out = [0]
    for _ in range(notes - 2):
        step = int(rng.choice([-2, -1, 1, 2], p=[0.1, 0.4, 0.4, 0.1]))
        out.append(int(np.clip(out[-1] + step, 0, len(SCALE) - 1)))
    return [*out, 0]


def wav(tune: list[int], rate: int = 16000, seconds: float = 0.2) -> bytes:
    t = np.arange(int(rate * seconds)) / rate
    fade = np.minimum(1, np.minimum(t, t[::-1]) * 100)
    sound = np.concatenate([np.sin(2 * np.pi * SCALE[n] * t) * fade for n in tune])
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((sound * 16000).astype("<i2").tobytes())
    return buffer.getvalue()
