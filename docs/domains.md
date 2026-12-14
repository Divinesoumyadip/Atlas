# Application domains: toy-sized versions, stated plainly

Numbers are in `results/s5.json`. Every task uses small generated data, sklearn digits or our
own book. **A high score here means the toy is easy**, not that the method is solved.

Weak or failed:
- Guessing a question's chapter from its words: 15% (34 examples, leave one out).
- Speaker identification: 26% for five computer voices, where chance is 20%.
- Word neighbours from 25 passages are mostly noise.
- "Human" evaluation was not done; there are no raters.

Changed after seeing results:
- The NeRF first scored below a blank image on an unseen view. Limiting density to a ball and
  using lower frequencies fixed it; because this was tuned on that view, 26 dB is optimistic.

Also note: text-to-speech is espeak-ng, an external program, not a model we built. "Pose" is two
corner points of a drawn box. Fraud/risk is an answer-similarity check, never proof of copying.
