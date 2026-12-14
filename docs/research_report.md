# Does writing numbers backwards help a small model handle larger numbers?

## Question
A 605k-weight transformer solves `ax+b=cx+d` almost perfectly at the trained size and fails on
larger numbers. Carrying runs from the lowest digit up, so writing numbers lowest digit first
might let it learn a rule that extends.

## Method
Same problems, model size, training settings and three seeds as the P4 worked-steps runs. The only
change: every number is written reversed. Scored on 500 unseen problems of the trained size and
500 with larger numbers. Code: `scripts/measure_p12.py`.

## Result

| Seed | Normal: trained size | Normal: larger | Reversed: trained size | Reversed: larger |
| --- | --- | --- | --- | --- |
| 0 | 99.2% | 3.4% | 100% | 2.6% |
| 1 | 99.8% | 1.8% | 100% | 3.8% |
| 2 | 99.8% | 2.8% | 100% | 2.6% |

**No useful effect on larger numbers** (mean 2.7% against 3.0%). The hypothesis is not supported.

## Limits
- Three seeds a side: an exact permutation test cannot give a two-sided p below 0.1, so this
  cannot show a small difference either way.
- One model size, one task, one way of making "larger", CPU-sized training.
- The tokenizer was rebuilt on reversed text, so its merges differ too.
- The slightly higher score at the trained size was not predicted; treat it as noise until tested.

## Other comparisons from this build

Retrieval, 34 test questions (`p6.json`): keyword (BM25) found the section in the top three 88%
of the time, meaning-based (LSA) 82%, both together 91%, with a reranker 85%. The intervals
overlap widely.

Fine-tuning on larger numbers only (`p7.json`, three seeds, mean):

| Model | Trained size | Larger |
| --- | --- | --- |
| Before | 99.6% | 2.7% |
| LoRA (24,576 trained weights) | 6.7% | 19.5% |
| All weights | 11.3% | 35.5% |
| Short LoRA | 4.7% | 6.3% |
| Short LoRA then DPO | 4.7% | 1.7% |

The model forgot what it knew, and DPO did not help. Mixing old and new examples is the obvious
next test and has not been run.
