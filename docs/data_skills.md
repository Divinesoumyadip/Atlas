# Data section: what was built and how far it goes

Numbers are in `results/s2.json`. All data is simulated.

- Spark runs in local mode on two cores. **Kafka and Flink were not run**; `warehouse/stream.py`
  only copies the idea of partitions and offsets on one machine, so nothing here is "at scale".
- Curation was tried on 2,000 generated documents, which is not large-scale.
- The annotation raters are two simple rules, not people (kappa -0.2 means they disagree more
  than chance). It tests the tooling only.
- ATLAS-Bench scores our checker 100% because the same project wrote both. It is useful for
  catching regressions and for scoring a different checker.
- dbt and Dagster usage reporting is switched off.
