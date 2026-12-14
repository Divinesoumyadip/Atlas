# ATLAS engineering notes

The full build log: how to run each phase, what was measured and what failed. The short version is in the main README.

An algebra tutor that answers only from the school's own books. Built up to **P12**. P13 (launch) is not started, and no student has used it.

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

### Run the app

```bash
uv run python scripts/build_data.py                     # book -> data/current/chunks.jsonl
(cd frontend && npm ci && npm run build)
export ATLAS_CHUNKS=data/current/chunks.jsonl ATLAS_WEB=frontend/dist
export ATLAS_TEACHER_TOKEN=choose-a-long-one             # needed for the teacher table
uv run uvicorn atlas.api.app:from_env --factory          # http://localhost:8000
```

`ATLAS_OCR=data/models/ocr.pt` turns on reading from pictures (made by `scripts/measure_p5.py`).
Reading aloud needs `espeak-ng`. Tests also need the DejaVu, Carlito and Caladea fonts.

## What is here

- `src/atlas/maths/`: linear algebra, calculus, probability and exact linear equations.
- `content/`: five original algebra chapters. Not reviewed by a teacher.
- `src/atlas/data/`: PDF extraction, chunking, versioning, quality checks, Postgres search.
- `src/atlas/mastery/`: simulated students and mastery models.
- `src/atlas/nn/`: autograd, optimisers and an MLP in NumPy.
- `src/atlas/llm/`: BPE tokenizer, transformer, training and evaluation.
- `src/atlas/checker/`: line-by-line marking of working, printed-text reader, difficulty.
- `src/atlas/tutor/`, `api/`, `frontend/`: cited answers, agent, memory, safety, web app.
- `src/atlas/rl/`, `media/`, `ops/`: hint choice, speech, model registry and drift.
- `deploy/`, `Dockerfile`: written, **never built or run**.
- `docs/`: research report, model cards, data, privacy and threat notes.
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

## Measured in P5 to P12

Everything here uses made-up data or our own book, on 2 CPU cores.

| Phase | Result | File |
| --- | --- | --- |
| P5 marking | mistakes found 100% (exact algebra, linear only); reason named correctly 74% | `p5.json` |
| P5 pictures | unseen fonts: 76% and 85% of lines read exactly | `p5.json` |
| P6 answers | right section in top 3: 91%; book questions answered 85%, others refused 87% | `p6.json` |
| P7 fine-tuning | larger numbers 2.7% to 19.5% with LoRA, but old skill falls from 99.6% to 6.7% | `p7.json` |
| P7 hints | learned policy 0.67, fixed rule 0.32, random 0.50, best 0.70 (simulated) | `p7.json` |
| P8 photo to marks | correct work marked wrong in 43% and 53% of cases | `p8.json` |
| P8 speech | spoken numbers 100% on an unseen computer voice | `p8.json` |
| P9 operations | registry, rollback, canary split and drift score run locally | `p9.json` |
| P10 speed | batching with cache about 20 times faster; 8-bit 99.2%, a quarter of the size | `p10.json` |
| P11 safety | every quoted sentence is in its source; 74% cite the expected section | `p11.json` |
| P11 distress | 6 of 10 test messages caught at first | `p11_before_phrase_fix.json` |
| P12 research | reversing digits did not help with larger numbers | `docs/research_report.md` |

## Failures to know about

- Do not mark from a picture without the student checking the text first.
- "Why does the inequality sign turn around" quotes section 3.1, not 3.2.
- The reason given for a mistake is wrong about one time in four.
- The distress check is a phrase list and alerts nobody.
- A student code is not a sign-in.
- The mastery model flatters weak students by about 7 points.
- API speed was measured inside one process, not over a network.

## Textbook licence (read before P1)

As checked on 14 December 2026, the web pages of OpenStax Elementary Algebra 2e state
CC BY-NC-SA 4.0 and forbid ingestion into large language models without written
permission. Do not add that book to ATLAS without it.

## Website on Netlify (plain JavaScript)

`netlify/` is a JavaScript port of the Python server: the same marking, search and mastery model, with no PyTorch. `npm test` checks it against answers the Python code gives (`scripts/export_netlify.py` writes them). It does not read photos or speak on the server; the page uses the browser's voice. Deploy with `npx netlify-cli deploy --prod` and set `ATLAS_TEACHER_TOKEN` as a secret in Netlify, never in the repo.
