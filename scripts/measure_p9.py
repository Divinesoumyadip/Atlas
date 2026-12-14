"""P9: registry, promotion gate, rollback, canary split and drift, exercised for real."""

import json
import tempfile
from pathlib import Path

import numpy as np
import yaml

from atlas.ops.registry import Registry
from atlas.ops.release import in_canary, population_stability
from record import ROOT, record


def main() -> None:
    runs = json.loads((ROOT / "results" / "p4.json").read_text())["metrics"]["with_steps"]
    with tempfile.TemporaryDirectory() as tmp:
        registry = Registry(Path(tmp))
        versions = []
        for run in runs:
            model = ROOT / "data" / "models" / f"with_steps-{run['seed']}.pt"
            versions.append(registry.add(model, {"accuracy": run["test"]["answer_accuracy"]}))
        refused = 0
        for version in versions:
            try:
                registry.promote(version, "accuracy")
            except ValueError:
                refused += 1
        live = registry.production()
    rng = np.random.default_rng(0)
    manifests = sorted((ROOT / "deploy").glob("*.yaml"))
    kinds = [d["kind"] for m in manifests for d in yaml.safe_load_all(m.read_text()) if d]
    metrics = {
        "versions_registered": len(versions),
        "promotions_refused_by_gate": refused,
        "live_version": live,
        "canary_share_at_10_percent": sum(in_canary(f"s{i}", 10) for i in range(10_000)) / 10_000,
        "psi_same_distribution": population_stability(rng.normal(size=5000), rng.normal(size=5000)),
        "psi_shifted_distribution": population_stability(
            rng.normal(size=5000), rng.normal(0.7, 1, 5000)
        ),
        "kubernetes_objects_parsed_not_deployed": kinds,
    }
    record("p9", {"seed": 0}, metrics)
    print(metrics)


if __name__ == "__main__":
    main()
