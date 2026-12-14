# ATLAS

An algebra tutor that answers only from the school's own books. Current phase: **P4, own small language model**.

## Run it

Needs Python 3.12 or newer and [uv](https://docs.astral.sh/uv/).

```bash
make setup     # create .venv from uv.lock
make check     # format, lint, types, tests
make db        # start a local Postgres; export the printed line as ATLAS_DSN
make measure   # write results/p0.json to p3.json (p1 needs ATLAS_DSN)
make train     # P4: six small training runs, about 20 minutes on 2 CPU cores
make skills    # rebuild SKILLS.md
```

## What is here

- `src/atlas/maths/`: linear algebra, calculus, probability and exact linear equations.
- `content/`: five original algebra chapters. Not reviewed by a teacher.
- `src/atlas/data/`: PDF extraction, chunking, versioning, quality checks, Postgres search.
- `src/atlas/mastery/`: simulated students and mastery models.
- `src/atlas/nn/`: autograd, optimisers and an MLP in NumPy.
- `src/atlas/llm/`: BPE tokenizer, transformer, training and evaluation.
- `eval/retrieval_questions.tsv`: 34 questions with the section that answers each.
- `SKILLS.md`: every checklist item, where it is used or when it is planned.
- `docs/layout.md`: where each later phase goes.

## Measured in P0

`results/p0.json` records seed, versions and metrics.

One known limit: `solve` can return a badly wrong answer with a tiny residual on
ill-conditioned matrices (the 12 x 12 Hilbert case in the results). Check the condition
of a problem before trusting its solution.

## Measured in P1

See `results/p1.json`. Extraction reproduces every paragraph of our own PDFs. Keyword search
finds the right section in its top 3 more often than the LSA vectors do.

Limits to keep in mind:

- The PDFs are simple: one column, no figures, no typeset equations, no scans.
- The same author wrote the passages and the questions, so recall is likely optimistic.
- With 25 passages, LSA cannot reduce dimensions, so it is close to plain TF-IDF.
- A hyphenated compound seen only once and split across lines loses its hyphen.
- The quality check reads only equations of the form `ax + b = cx + d`, in marked examples.

Database tests are skipped without `ATLAS_DSN`. `docker-compose.yml` is untested.

## Measured in P2 (simulated students, 5 cohorts, unseen students)

| Model | Log loss (lower is better) | AUC |
| --- | --- | --- |
| Base rate | 0.670 | 0.500 |
| Logistic regression | 0.574 | 0.751 |
| Gradient boosting | 0.572 | 0.752 |
| True probability (ceiling) | 0.513 | 0.812 |

Boosting wins on all five seeds but by under 0.005, so logistic regression is the sensible
choice. Isotonic calibration did not help. New students are harder: log loss 0.635 on their
first five attempts. None of this shows how the models behave with real children.

## Measured in P3

Our NumPy autograd and PyTorch give the same loss at every step (largest difference about
3e-15) for SGD with momentum, Adam and AdamW. Test accuracy on 8x8 digits is 97 to 98%.

## Measured in P4 (about 605,000 parameters, CPU, 3 seeds)

| Exact answers | With steps | Answer only |
| --- | --- | --- |
| Unseen equations, same number range | 99.6% | 99.5% |
| Larger numbers than in training | 2.7% | 2.8% |

- Writing steps made no measurable difference on this task.
- The models do not generalise to larger numbers. They have not learned a general method.
- A first run showed about 87% with steps and under 1% without. That was a tokenizer bug
  (merges crossed the end of the prompt). See `results/p4_tokenizer_bug.json`.
- `GPU_CONFIG` is defined for a rented GPU but has never been trained.

## Textbook licence (read before P1)

As checked on 14 December 2026, the web pages of OpenStax Elementary Algebra 2e state
CC BY-NC-SA 4.0 and forbid ingestion into large language models without written
permission. Do not add that book to ATLAS without it.
