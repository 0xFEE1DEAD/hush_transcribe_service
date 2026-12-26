"""Declarative progress tree."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True, slots=True)
class Stage:
    key: str
    weight: float
    stages: Sequence["Stage"] = ()

    def __post_init__(self) -> None:
        """Freeze child definitions even when configured with a list."""
        if not self.key or not isfinite(self.weight) or self.weight <= 0:
            msg = "Expected a key and a positive finite stage weight"
            raise ValueError(msg)
        object.__setattr__(self, "stages", tuple(self.stages))
