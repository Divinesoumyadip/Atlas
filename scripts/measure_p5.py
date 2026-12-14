"""P5: step marking, mistake reasons, photo-to-text and question difficulty."""

import random

import torch
from sklearn.metrics import accuracy_score

from atlas.checker import difficulty, ocr
from atlas.checker.steps import check_working
from atlas.checker.synthetic import SKILLS, working
from record import ROOT, record


def marking(n: int, seed: int) -> dict[str, float]:
    rng = random.Random(seed)
    lines = right = caught = wrong = named = 0
    for i in range(n):
        skill = SKILLS[i % 3]
        kinds = [None, "sign", "arithmetic"] + (["bracket"] if skill == "brackets" else [])
        w = working(rng, skill, rng.choice(kinds))
        marks = check_working(w.question, w.lines)
        for j, mark in enumerate(marks):
            lines += 1
            right += mark.correct == (j != w.wrong_at)
        if w.wrong_at is not None:
            wrong += 1
            caught += marks[w.wrong_at].correct is False
            named += marks[w.wrong_at].mistake == w.mistake
    return {
        "lines": lines,
        "line_accuracy": right / lines,
        "mistakes": wrong,
        "mistakes_caught": caught / wrong,
        "reason_correct": named / wrong,
    }


def main() -> None:
    torch.set_num_threads(2)
    model = ocr.train()
    (ROOT / "data" / "models").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), ROOT / "data" / "models" / "ocr.pt")
    reading = {}
    for group, fonts in (("training_fonts", ocr.TRAIN_FONTS), ("unseen_fonts", ocr.TEST_FONTS)):
        for face in fonts:
            rng = random.Random(5)
            total = exact = chars = good = 0
            for i in range(60):
                w = working(rng, SKILLS[i % 3])
                truth = [w.question, *w.lines]
                got = ocr.read(model, ocr.render(truth, face, noise=0.03, seed=i))
                for k, line in enumerate(truth):
                    read = got[k] if k < len(got) else ""
                    total += 1
                    exact += read == line
                    chars += len(line)
                    good += sum(a == b for a, b in zip(line, read, strict=False))
            reading[face] = {
                "group": group,
                "line_exact": exact / total,
                "character_accuracy": good / chars,
            }
    train_set = difficulty.simulated_questions(2000, 0)
    test_set = difficulty.simulated_questions(1000, 1)
    clf = difficulty.train(train_set)
    y = [label for _, label in test_set]
    predicted = clf.predict([difficulty.features(q) for q, _ in test_set])
    metrics = {
        "marking": marking(3000, 11),
        "ocr": reading,
        "difficulty": {
            "accuracy": float(accuracy_score(y, predicted)),
            "always_majority": max(sum(y), len(y) - sum(y)) / len(y),
        },
    }
    record("p5", {"data": "synthetic", "ocr_per_font": 1500, "ocr_epochs": 6}, metrics)
    print(metrics)


if __name__ == "__main__":
    main()
