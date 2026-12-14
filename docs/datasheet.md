# Data

| Data | Made by | Size | Licence and limits |
| --- | --- | --- | --- |
| Textbook, 5 chapters | written for this project (`content/`) | 25 passages | see `content/LICENCE.md`; not reviewed by a teacher |
| Search questions | written for this project (`eval/`) | 34 test, 27 dev, 15 out of scope | same author as the book, so wording is friendlier than a student's |
| Equations and worked steps | generators (`llm/data.py`, `checker/synthetic.py`) | as needed, seeded | only linear equations with one letter |
| Simulated students | `mastery/simulate.py` | as needed, seeded | built from our own assumptions about learning |
| Rendered text and speech | installed fonts, espeak-ng | made at run time | fonts and espeak-ng keep their own licences; espeak-ng (GPL) runs as a separate program |

No real student data was used. Public textbooks were left out after checking their terms
(`content/LICENCE.md`).
