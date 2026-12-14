"""Section 5, application domains. Small tasks on made-up or our own data."""

import json
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.datasets import load_digits
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import StandardScaler

from atlas.data.pipeline import build
from atlas.domains import audio, language, learning, vision
from atlas.mastery.features import build_table, split_by_student
from atlas.mastery.simulate import simulate
from measure_p6 import questions
from record import record
from render_books import render_all


def main() -> None:
    torch.set_num_threads(2)
    out: dict[str, object] = {}
    with tempfile.TemporaryDirectory() as tmp:
        render_all(Path(tmp))
        chunks = build(Path(tmp)).chunks
    sentences = [
        s.strip() for c in chunks for s in c.text.replace("\n", " ").split(". ") if s.strip()
    ]
    vectors = language.embeddings(sentences)

    def near(word: str) -> list[str]:
        v = vectors[word]
        score = {
            w: float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-9))
            for w, u in vectors.items()
            if w != word
        }
        return sorted(score, key=score.__getitem__, reverse=True)[:5]

    out["embeddings_neighbours"] = {w: near(w) for w in ("equation", "number") if w in vectors}
    out["seq2seq_words_to_equation_exact"] = language.translate_experiment(1500, 300, 15)
    out["masked_encoder_symbol_accuracy"] = language.mask_experiment(300)
    rows = [[r["section"], r["question"]] for r in questions("retrieval_questions.tsv")]
    chapters = [r[0].split(".")[0] for r in rows]
    counts = CountVectorizer()
    bags = counts.fit_transform([r[1] for r in rows])
    hits = []
    for i in range(len(rows)):
        keep = [j for j in range(len(rows)) if j != i]
        model = MultinomialNB().fit(bags[keep], [chapters[j] for j in keep])
        hits.append(model.predict(bags[[i]])[0] == chapters[i])
    out["question_topic_leave_one_out_accuracy"] = float(np.mean(hits))
    out["entities_example"] = language.entities("Three times x plus 2 equals 14")

    first = [c for c in chunks if c.section.startswith("1.")][:2]
    body = [
        s.strip() + "." for c in first for s in c.text.replace("\n", " ").split(". ") if s.strip()
    ]
    summary = language.summarise(body, 3)
    reference = (
        "A variable is a letter that stands for a number. An expression has no equals sign "
        "and cannot be solved. To evaluate it, put the number in place of the letter."
    )

    def scores(picked: list[str]) -> dict[str, float]:
        text = " ".join(picked)
        return {
            "rouge_l": language.rouge_l(text, reference),
            "bleu": language.bleu(text, reference),
        }

    # The reference was written by hand for this test; no people rated the summaries.
    out["summary_vs_handwritten_reference"] = {
        "textrank": scores(summary),
        "first_three_sentences": scores(body[:3]),
        "picked_the_first_three": summary == body[:3],
    }

    out["segmentation_iou"] = vision.segment_experiment(200)
    out["detection_at_iou_0.5"] = vision.detect_experiment(600)
    out["keypoint_error_pixels"] = vision.keypoint_experiment(500)
    paths = [[(2.0 * t, 5.0), (40 - 2.0 * t, 25.0)] for t in range(10)]
    noisy = [
        [(x + n, y - n) for x, y in frame]
        for frame, n in zip(paths, np.random.default_rng(0).normal(0, 0.3, 10), strict=True)
    ]
    out["tracking_id_switches"] = sum(ids != [0, 1] for ids in vision.track(noisy))
    out["video_direction_accuracy"] = vision.video_experiment(150)
    out["image_text_retrieval_accuracy"] = vision.image_text_experiment(200)
    digits = torch.tensor(load_digits().data / 16, dtype=torch.float32)
    made = vision.diffusion_experiment(digits, 3000)

    def nearest(a: torch.Tensor) -> float:
        return float(torch.cdist(a, digits).min(1).values.mean())

    out["diffusion_mean_distance_to_nearest_real_digit"] = {
        "generated": nearest(made),
        "random_pixels": nearest(torch.rand(64, 64)),
    }
    out["nerf_unseen_view_psnr_db"] = vision.nerf_experiment(600)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        voices = ["en-us+m1", "en-us+m3", "en-us+m7", "en-us+f2", "en-us+f4"]
        out["speaker_id_accuracy_5_computer_voices"] = audio.speaker_experiment(voices)
    out["melody"] = {"notes": audio.melody(8, 0), "wav_bytes": len(audio.wav(audio.melody(8, 0)))}

    rng = np.random.default_rng(0)
    users, items = rng.normal(0, 1, (300, 2)), rng.normal(0, 1, (60, 2))
    truth = users @ items.T
    seen = rng.random(truth.shape) < 0.3
    observed = np.where(seen, truth + rng.normal(0, 0.3, truth.shape), 0)
    guess = learning.factorise(observed, seen, 2)
    mean_guess = observed.sum(0) / np.maximum(seen.sum(0), 1)
    out["recommender_rmse_on_unseen"] = {
        "factorisation": float(np.sqrt(((guess - truth)[~seen] ** 2).mean())),
        "item_average": float(np.sqrt(((mean_guess - truth)[~seen] ** 2).mean())),
    }
    out["graph_net_rmse_hidden_topic"] = learning.graph_experiment(2000, 200)

    t = build_table(simulate(1000, 0))
    train, _, test = split_by_student(t, 0)
    scale = StandardScaler().fit(t.x[train])
    x, xt = scale.transform(t.x[train]), scale.transform(t.x[test])
    y, yt = t.y[train], t.y[test]
    net = learning.tabular_net(
        torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32), 5
    )
    with torch.no_grad():
        p = torch.sigmoid(net(torch.tensor(xt, dtype=torch.float32))[:, 0]).numpy()
    boost = HistGradientBoostingClassifier(random_state=0).fit(x, y)
    out["tabular_log_loss"] = {
        "network": float(log_loss(yt, p)),
        "boosting": float(log_loss(yt, boost.predict_proba(xt)[:, 1])),
    }
    students = t.student[train]
    parts = [(x[students % 5 == k], y[students % 5 == k].astype(float)) for k in range(5)]
    w = learning.federated(parts, 40)
    central = LogisticRegression(max_iter=2000).fit(x, y)
    fed_p = 1 / (1 + np.exp(-(np.c_[xt, np.ones(len(xt))] @ w)))
    out["federated_log_loss"] = {
        "federated_5_schools": float(log_loss(yt, fed_p)),
        "pooled": float(log_loss(yt, central.predict_proba(xt))),
    }

    small = torch.nn.Sequential(
        torch.nn.Linear(t.x.shape[1], 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)
    )
    blob, loaded = learning.export_for_device(small, torch.zeros(1, t.x.shape[1]))
    torch.set_num_threads(1)
    example = torch.randn(1, t.x.shape[1])
    start = time.perf_counter()
    for _ in range(1000):
        loaded(example)
    out["edge_export"] = {
        "bytes": len(blob),
        "ms_per_call_one_thread": (time.perf_counter() - start),
        "same_as_original": bool(torch.allclose(loaded(example), small(example))),
    }

    key = list(rng.integers(0, 4, 20))
    answers = [
        [int(k) if rng.random() < 0.6 else int(rng.integers(0, 4)) for k in key] for _ in range(30)
    ]
    answers[7] = list(answers[3])
    top = learning.shared_wrong_answers(answers, [int(k) for k in key])[0]
    out["integrity_copied_pair_ranked_first"] = {top[0], top[1]} == {3, 7}
    record(
        "s5",
        {"seed": 0, "data": "generated, sklearn digits, own book"},
        json.loads(json.dumps(out)),
    )
    print(json.dumps(out))


if __name__ == "__main__":
    main()
