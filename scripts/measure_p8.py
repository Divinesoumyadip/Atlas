"""P8: generated examples, photo to marked working end to end, and computer speech."""

import random

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression

from atlas.checker import ocr
from atlas.checker.steps import check_working
from atlas.checker.synthetic import SKILLS, working
from atlas.media.examples import worked_example
from atlas.media.speech import log_mel, synthesise
from record import ROOT, record

VOICES_TRAIN = ("en-gb", "en-us", "en-gb-scotland", "en-029")
VOICE_TEST = "en-gb-x-rp"


def photo(n: int) -> dict[str, dict[str, float]]:
    model = ocr.network()
    model.load_state_dict(torch.load(ROOT / "data" / "models" / "ocr.pt", weights_only=True))
    model.eval()
    out = {}
    for face in ocr.TEST_FONTS:
        rng = random.Random(8)
        same = false_cross = correct_total = 0
        for i in range(n):
            skill = SKILLS[i % 3]
            w = working(rng, skill, rng.choice([None, "sign", "arithmetic"]))
            truth = [m.correct for m in check_working(w.question, w.lines)]
            read = ocr.read(model, ocr.render([w.question, *w.lines], face, noise=0.03, seed=i))
            try:
                got = [m.correct for m in check_working(read[0], read[1:])]
            except (ValueError, IndexError):
                got = []
            same += got == truth
            if w.mistake is None:
                correct_total += 1
                false_cross += False in got
        out[face] = {
            "verdicts_all_match": same / n,
            "correct_work_marked_wrong": false_cross / correct_total,
        }
    return out


def speech() -> dict[str, float]:
    def data(voices: tuple[str, ...]) -> tuple[np.ndarray, list[int]]:
        x, y = [], []
        for voice in voices:
            for speed in (120, 150, 180):
                for pitch in (30, 50, 70):
                    for number in range(21):
                        samples, rate = synthesise(str(number), voice, speed, pitch)
                        x.append(log_mel(samples, rate).ravel())
                        y.append(number)
        return np.array(x), y

    x, y = data(VOICES_TRAIN)
    clf = LogisticRegression(max_iter=2000).fit(x, y)
    xt, yt = data((VOICE_TEST,))
    return {
        "unseen_voice_accuracy": float(clf.score(xt, yt)),
        "chance": 1 / 21,
        "test_clips": len(yt),
    }


def main() -> None:
    torch.set_num_threads(1)
    examples = [worked_example(SKILLS[i % 3], i) for i in range(2000)]
    metrics = {
        "examples_generated_and_verified": len(examples),
        "distinct_questions": len({str(e["question"]) for e in examples}),
        "photo_to_marks": photo(150),
        "spoken_numbers": speech(),
    }
    record("p8", {"voices_train": VOICES_TRAIN, "voice_test": VOICE_TEST}, metrics)
    print(metrics)


if __name__ == "__main__":
    main()
