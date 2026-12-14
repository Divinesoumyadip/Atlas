"""A file-backed log in the shape of a Kafka topic: partitions, offsets, replay.

It is not Kafka: one process, one machine, no replication.
"""

import json
import zlib
from collections import Counter
from pathlib import Path
from typing import Any


class Log:
    def __init__(self, root: Path, partitions: int = 4) -> None:
        if partitions < 1:
            raise ValueError("need at least one partition")
        root.mkdir(parents=True, exist_ok=True)
        self.paths = [root / f"{i}.jsonl" for i in range(partitions)]
        for path in self.paths:
            path.touch()

    def send(self, key: str, value: dict[str, Any]) -> int:
        """Same key, same partition, so one student's events stay in order."""
        partition = zlib.crc32(key.encode()) % len(self.paths)
        with self.paths[partition].open("a") as out:
            out.write(json.dumps(value) + "\n")
        return partition

    def read(self, partition: int, offset: int) -> list[dict[str, Any]]:
        lines = self.paths[partition].read_text().splitlines()
        return [json.loads(x) for x in lines[offset:]]


class Counts:
    """A consumer keeping right/total per skill. State and offsets are saved together."""

    def __init__(self, log: Log, checkpoint: Path) -> None:
        self.log, self.checkpoint = log, checkpoint
        saved = json.loads(checkpoint.read_text()) if checkpoint.exists() else {}
        self.offsets: list[int] = saved.get("offsets", [0] * len(log.paths))
        self.right: Counter[str] = Counter(saved.get("right", {}))
        self.total: Counter[str] = Counter(saved.get("total", {}))

    def poll(self, limit: int | None = None) -> int:
        done = 0
        for partition, offset in enumerate(self.offsets):
            events = self.log.read(partition, offset)[:limit]
            for event in events:
                self.total[event["skill"]] += 1
                self.right[event["skill"]] += event["correct"]
            self.offsets[partition] += len(events)
            done += len(events)
        pending = self.checkpoint.with_suffix(".tmp")
        pending.write_text(
            json.dumps({"offsets": self.offsets, "right": self.right, "total": self.total})
        )
        pending.replace(self.checkpoint)
        return done
