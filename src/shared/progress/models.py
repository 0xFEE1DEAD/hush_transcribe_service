"""Declarative progress tree."""

from dataclasses import dataclass
from math import isfinite
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, slots=True)
class Stage:
    key: str
    weight: float
    stages: Sequence[Stage] = ()

    def __post_init__(self) -> None:
        """Freeze child definitions even when configured with a list."""
        if not self.key or not isfinite(self.weight) or self.weight <= 0:
            msg = "Expected a key and a positive finite stage weight"
            raise ValueError(msg)
        object.__setattr__(self, "stages", tuple(self.stages))
