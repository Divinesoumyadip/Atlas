# ATLAS: an algebra tutor that marks your working

**Live:** https://atlas-algebra.netlify.app

ATLAS checks a student's algebra **line by line**, says exactly where the first mistake is and what kind it was, and answers questions **only with sentences from the school's own textbook**, with the section and page. It never invents an answer.

<p>
  <img src="docs/img/start.png" width="230" alt="Start screen" />
  <img src="docs/img/practise.png" width="230" alt="Marked working with the maths keypad" />
  <img src="docs/img/teacher.png" width="230" alt="Teacher view" />
</p>

## The problem

A student solves `3x + 2 = 14` and writes `3x = 16`. The final answer is wrong, but the real problem is one line: a sign changed when a term moved across the equals sign.

- A teacher with 40 students cannot mark every line of everyone's working.
- A chatbot gives the final answer, or confidently makes one up, and it does not follow the textbook the class uses.
- Students get a mark, not the reason, and the teacher sees scores, not which mistake each child keeps making.

## What ATLAS does

1. **Marks every line.** Each step gets a tick or a cross. A wrong line is named: sign error, bracket not expanded, arithmetic slip, or carried over from an earlier mistake.
2. **Answers from the book.** A question returns one or two sentences copied from the textbook, with section and page. If the book does not cover it, ATLAS says so.
3. **Picks the next question.** A small model estimates how well the student knows each skill and sets the weakest one next.
4. **Shows the teacher who needs help.** Students are listed weakest first, with their most common mistake and a suggested next step. A teacher can delete any student's data.

## How it works

```mermaid
flowchart LR
  S[Student on phone] -->|working lines| UI[Web page: maths keypad]
  UI -->|HTTPS| F[Netlify Function]
  F --> C[Checker: exact fractions, no eval]
  F --> R[Retrieval: BM25 + LSA, rank fusion]
  F --> M[Mastery model: logistic regression]
  R --> B[(Textbook passages)]
  M --> D[(Netlify Blobs: attempts per student code)]
  T[Teacher + token] --> F
```

- **Checker.** Each line is parsed into a linear equation with exact fractions (BigInt, no floating point, no `eval`). A line is correct if it has the same solution as the question. When it is wrong, ATLAS tries the likely slips (a sign not flipped, a bracket half expanded) to name the mistake.
- **Retrieval.** BM25 keyword search and an LSA vector search are merged by reciprocal rank fusion. If the best passage does not cover enough of the question's words, ATLAS refuses instead of guessing.
- **Mastery.** Logistic regression over 16 features from the student's history, trained on simulated students.
- **Safety.** Messages about self-harm or abuse get a support message (Tele-MANAS 14416, child helpline 1098, 112) before anything else. This is a phrase list, not a full safety system.

## Technology

| Layer | Used |
| --- | --- |
| Website | plain HTML, CSS and JavaScript, built with Vite; Literata and Hanken Grotesk fonts |
| Server (live) | Netlify Functions (Node 22, no TypeScript), Netlify Blobs for storage |
| Server (reference) | Python 3.12, FastAPI, PyTorch, scikit-learn, NumPy, Postgres with pgvector |
| Models | exact linear-equation checker, BM25 and LSA retrieval, logistic regression mastery model |
| Research code | NumPy autograd, a small transformer, LoRA fine-tuning, reinforcement learning for hints, OCR, speech |
| Quality | ruff, strict mypy, pytest (90% coverage gate), Node tests, GitHub Actions |

The Python server is the reference. The JavaScript server is a port of it, and `npm test` checks that both give the **same** replies, marks and citations on 902 messages, plus the same search ranking and mastery scores.

## Results

Measured on made-up or our own data, on 2 CPU cores (details in [docs/ENGINEERING_NOTES.md](docs/ENGINEERING_NOTES.md)):

| What | Result |
| --- | --- |
| Wrong lines found by the checker | 100% (linear equations only) |
| Mistake kind named correctly | 74% |
| Right section in the top 3 search results | 91% |
| Book questions answered / other questions refused | 85% / 87% |
| Mastery model vs. guessing the average (log loss) | 0.574 vs. 0.670 |
| Every quoted sentence found in its source | 100% |

## Honest limits

- **Sample book only.** The live site knows 25 passages from original chapters written for this project. It has not been reviewed by a teacher, and no student has used it yet.
- **Linear equations only.** No fractions as questions, inequalities or word problems yet.
- **A student code is not a login.** Anyone who knows a code can see that student's progress.
- **Photo reading and server speech** exist in the Python version but not on the live site. The live site uses the browser's voice.
- **The mistake reason is wrong about one time in four**, and the safety check is a phrase list that alerts nobody.
- The Docker, Kubernetes and GPU files were written but never run.

## Run it

Website and JavaScript server:

```bash
npm ci && npm test                              # parity tests against the Python answers
npm ci --prefix frontend && npm run build --prefix frontend
ATLAS_TEACHER_TOKEN=choose-a-long-one node netlify/local.mjs    # http://localhost:8888
```

Deploy to Netlify: `npx netlify-cli deploy --prod`. Set `ATLAS_TEACHER_TOKEN` as a **secret** in Netlify. Never commit it.

Python reference server, research code and all measurements: see [docs/ENGINEERING_NOTES.md](docs/ENGINEERING_NOTES.md).

To use a real textbook, put the PDF in a folder, build it with `atlas.data.pipeline`, then run `uv run python scripts/export_netlify.py` and deploy again.

## Repository map

| Path | What is in it |
| --- | --- |
| `frontend/` | the web page |
| `netlify/` | the JavaScript server, its tests and the exported data |
| `src/atlas/checker`, `tutor`, `mastery`, `api` | the Python reference version |
| `src/atlas/nn`, `llm`, `rl`, `media`, `ops` | research code: autograd, transformer, hints, speech, registry |
| `content/` | original algebra chapters used as the sample book |
| `docs/` | model cards, privacy and threat notes, research report, engineering notes |
| `SKILLS.md` | the full AI/ML skills checklist and where each skill is used |

## Textbook licence

Only add a book the school owns or has written permission to use. As checked on 14 December 2026, OpenStax Elementary Algebra 2e is CC BY-NC-SA 4.0 and forbids ingestion into large language models without written permission, so it is not included.
