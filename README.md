# ATLAS

An algebra tutor that answers only from the school's own books. Current phase: **P0, foundations**.

## Run it

Needs Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```bash
make setup     # create .venv from uv.lock
make check     # format, lint, types, tests
make measure   # write results/p0.json
make skills    # rebuild SKILLS.md
```

## What is here

- `src/atlas/maths/`: linear algebra, calculus, probability and exact linear equations.
- `SKILLS.md`: every checklist item, where it is used or when it is planned.
- `docs/layout.md`: where each later phase goes.

## Measured in P0

`results/p0.json` records seed, versions and metrics.

One known limit: `solve` can return a badly wrong answer with a tiny residual on
ill-conditioned matrices (the 12 x 12 Hilbert case in the results). Check the condition
of a problem before trusting its solution.

## Textbook licence (read before P1)

As checked on 14 December 2026, the web pages of OpenStax Elementary Algebra 2e state
CC BY-NC-SA 4.0 and forbid ingestion into large language models without written
permission. Do not add that book to ATLAS without it.
