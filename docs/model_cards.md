# Model cards

All models are small, trained from scratch on synthetic data, on CPU. None has been tried with a
real student. Numbers come from `results/`.

## Equation solver (`llm/model.py`, about 605k weights)

- Use: research only. The app never asks it for an answer.
- Data: generated equations `ax+b=cx+d`.
- Quality: 99.6% on unseen equations of the trained size, about 3% on larger numbers.
- 8-bit weights: 99.2% and a quarter of the size (`p10.json`).

## Photo reader (`checker/ocr.py`)

- Use: reads printed lines into the text box; the student checks them before marking.
- Data: characters drawn from installed fonts. No handwriting, no real photos.
- Quality: 76% and 85% of lines exact on two unseen fonts.
- Failure: marked through to verdicts, 43% and 53% of correct workings had at least one line
  marked wrong because of a misread. Never mark from a photo without the student's check.

## Mastery model (`mastery/models.py`, logistic regression)

- Use: picks which skill to practise. Not for grades, streaming or any decision about a child.
- Data: simulated students.
- Quality: AUC 0.75. It predicts about 7 points too high for the weakest third and 6 points too
  low for the strongest third (`p11.json`), so weak students can look more ready than they are.

## Spoken number classifier (`scripts/measure_p8.py`)

- An experiment, not in the app. 100% on an unseen *computer* voice (espeak-ng); this says
  nothing about people.

## Difficulty classifier (`checker/difficulty.py`)

- An experiment. 83.5% against a rule that was planted in the simulated data.
