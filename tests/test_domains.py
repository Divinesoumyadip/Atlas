import io
import warnings
import wave

import numpy as np
import pytest
import torch

from atlas.domains import audio, language, learning, vision


def test_language_tasks() -> None:
    words = language.embeddings(["a cat sat", "a dog sat", "the sun rose"], size=4)
    assert words["cat"] @ words["dog"] > words["cat"] @ words["sun"]
    assert all("x" in e for _, e in language.phrases(5, 0))
    assert language.translate_experiment(300, 20, 2) >= 0
    assert language.mask_experiment(150) > 0.8
    assert language.entities("x plus 2 = 5")[1] == ("OPERATOR", "plus")
    text = ["cats like milk", "dogs like milk too", "rockets fly far"]
    assert language.summarise(text, 2) == text[:2]
    with pytest.raises(ValueError):
        language.summarise(text, 4)
    same = "move the number to the other side"
    assert language.bleu(same, same) == 1 and language.rouge_l(same, same) == 1
    assert language.bleu("a b", "c d") == 0 and language.rouge_l("a", "b") == 0
    assert language.bleu("a b c d e", "f g h i j") == 0
    chat = language.Dialogue()
    assert chat.reply("help") != chat.reply("help")
    assert "not give" in chat.reply("give me the answer")


def test_vision_tasks() -> None:
    assert vision.segment_experiment(60) > 0.5
    assert 0 <= vision.detect_experiment(20) <= 1
    assert vision.keypoint_experiment(150) < 6
    box = torch.tensor([[0.5, 0.5, 0.2, 0.2]])
    assert vision.iou(box, box).item() == pytest.approx(1)
    assert vision.track([[(0, 0)], [(1, 0)], [(2, 0), (50, 50)]]) == [[0], [0], [0, 1]]
    video = vision.video_experiment(60)
    assert video["frames_in_order"] > video["frames_averaged"]
    assert vision.image_text_experiment(80) > 0.8
    made = vision.diffusion_experiment(torch.zeros(50, 16), 100)
    assert made.shape == (64, 16) and made.mean() < 0.4
    assert vision.nerf_experiment(250, side=12) > 16


def test_audio_tasks() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert audio.speaker_experiment(["en-us+m1", "en-us+f4"]) > 0.6
    tune = audio.melody(10, 1)
    assert tune[0] == tune[-1] == 0 and len(tune) == 10
    with wave.open(io.BytesIO(audio.wav(tune))) as sound:
        assert sound.getnframes() == 10 * 3200
    with pytest.raises(ValueError):
        audio.melody(1, 0)


def test_learning_tasks() -> None:
    rng = np.random.default_rng(0)
    truth = np.outer(rng.normal(size=30), rng.normal(size=20))
    seen = rng.random(truth.shape) < 0.6
    guess = learning.factorise(np.where(seen, truth, 0), seen, 1, ridge=0.1)
    assert np.abs((guess - truth)[~seen]).mean() < 0.3
    out = learning.graph_experiment(300, 60)
    assert out["topic_graph"] < out["no_links"]
    x = torch.randn(600, 3)
    y = (x[:, 0] > 0).float()
    model = learning.tabular_net(x, y, 20)
    assert ((model(x)[:, 0] > 0).float() == y).float().mean() > 0.9
    data = x.numpy().astype(np.float64)
    w = learning.federated([(data[:300], y[:300].numpy()), (data[300:], y[300:].numpy())], 20)
    assert ((data @ w[:3] + w[3] > 0) == y.numpy()).mean() > 0.9
    with pytest.raises(ValueError):
        learning.federated([], 1)
    blob, loaded = learning.export_for_device(model, x[:1])
    assert len(blob) > 100
    torch.testing.assert_close(loaded(x[:1]), model(x[:1]))
    assert learning.shared_wrong_answers([[1, 2], [1, 2], [0, 0]], [0, 0]) == [(0, 1, 2)]
