# Deep learning: results, including the ones that did not work

Numbers are in `results/s4.json` (8,000 MNIST training digits, 2,000 test, one seed each).
Get the data with `scripts/fetch_mnist.py`. The npm package is MIT; the digits are MNIST.

- **Transfer did not help.** With 100 images of new digits, training from scratch (86%) beat
  frozen pretrained features (63%).
- **Self-supervised features were no better than raw pixels** (79% against 80% with 200 labels),
  though much better than an untrained network (56%).
- Dropout and weight decay moved test accuracy by half a point at most.
- Mixed precision (bfloat16 on CPU) was not faster.
- Pruning 90% of weights without retraining destroyed the model (39%).
- The state-space layer is a small diagonal version, not Mamba. The mixture of experts
  computes every expert and then ignores some, so it saves no time.
- "Distributed" means two processes on one machine.
