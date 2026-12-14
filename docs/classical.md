# Classical machine learning: results worth knowing

Numbers are in `results/s3.json`. All data is simulated.

- The three boosting libraries are within 0.002 log loss of each other.
- AutoML first did worse than the library defaults (0.597 against 0.588) because it compared
  settings on small samples. Using all the data in the last round gave 0.571. That change was
  made after seeing the test score, so treat the gain with caution.
- **Active learning did worse than random** at 60 labels (78% against 80%).
- SHAP and LIME agree only moderately on one prediction, so do not read either as the reason.
- The uplift correlation near 1.0 is because the simulated effect depends on one visible number.
- `AutoML` here is successive halving over one model family, not a full AutoML system.
