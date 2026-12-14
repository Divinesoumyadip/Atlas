# ATLAS

An algebra tutor that answers only from the school's own books. Current phase: **P1, data platform**.

## Run it

Needs Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
make setup     # create .venv from uv.lock
make check     # format, lint, types, tests
make db        # start a local Postgres; export the printed line as ATLAS_DSN
make measure   # write results/p0.json and p1.json (needs ATLAS_DSN)
make skills    # rebuild SKILLS.md
```

## What is here

- `src/atlas/maths/`: linear algebra, calculus, probability and exact linear equations.
- `content/`: five original algebra chapters. Not reviewed by a teacher.
- `src/atlas/data/`: PDF extraction, chunking, versioning, quality checks, Postgres search.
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

## Textbook licence (read before P1)

As checked on 14 December 2026, the web pages of OpenStax Elementary Algebra 2e state
CC BY-NC-SA 4.0 and forbid ingestion into large language models without written
permission. Do not add that book to ATLAS without it.
