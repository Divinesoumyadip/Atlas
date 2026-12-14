# Layout

| Path | Holds | Arrives |
| --- | --- | --- |
| `src/atlas/maths/` | Maths written from scratch | P0 |
| `src/atlas/data/` | Ingestion, chunking, quality checks | P1 |
| `src/atlas/mastery/` | Knowledge tracing | P2 |
| `src/atlas/nn/` | Autograd, optimisers, MLP | P3 |
| `src/atlas/llm/` | Tokenizer, transformer, training | P4 |
| `src/atlas/models/` | Step checker, OCR, difficulty | P5 |
| `src/atlas/tutor/`, `src/atlas/api/` | Retrieval, agent, FastAPI | P6 |
| `content/`, `eval/` | Original chapters, test questions | P1 |
| `frontend/` | Student and teacher interface | P6 |
| `data/` | Local data, never committed | P1 |
| `results/` | One JSON record per measured run | P0 |

A folder is created when its first code is written.
