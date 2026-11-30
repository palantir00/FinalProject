"""Progress of a recording session: which scenes already have a successful demonstration.

Human demonstrations are recorded on the same scenes as the expert's (seeds 0, 1, 2, ...),
one scene after another. A failed attempt is saved too (with success = False) and the same
scene is tried again, so the first N successful demonstrations always cover seeds 0..N-1:
exactly the scenes of the expert's first N demonstrations.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

# Why an attempt ended (stored with every attempt as "end_reason").
SUCCESS, TIME_LIMIT, ABORTED = "success", "time_limit", "aborted"


@dataclass
class RecordingProgress:
    seeds: range  # the scenes to record, in order
    successful: set[int] = field(default_factory=set)  # seeds with a successful demonstration
    attempts: Counter = field(default_factory=Counter)  # seed -> attempts so far (any outcome)

    @classmethod
    def from_attributes(cls, seeds: range, demo_attributes: list[dict[str, Any]]):
        """Progress from the attributes of the episodes already in the file."""
        progress = cls(seeds)
        for attributes in demo_attributes:
            progress.add(int(attributes["seed"]), bool(attributes["success"]))
        return progress

    def add(self, seed: int, success: bool) -> None:
        self.attempts[seed] += 1
        if success:
            self.successful.add(seed)

    def next_seed(self) -> int | None:
        """The first scene without a successful demonstration (None when all are done)."""
        return next((seed for seed in self.seeds if seed not in self.successful), None)

    @property
    def num_done(self) -> int:
        return sum(seed in self.successful for seed in self.seeds)
