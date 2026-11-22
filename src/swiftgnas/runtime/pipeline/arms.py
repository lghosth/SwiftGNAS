from __future__ import annotations
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Literal


@dataclass(frozen=True, slots=True)
class ArmConfig:
    name: str
    c3_signal: Literal["rl"]
    rl_num_rounds: int = 50


ARM_PRESETS: Mapping[str, ArmConfig] = MappingProxyType(
    {"RL_search": ArmConfig("RL_search", c3_signal="rl", rl_num_rounds=50)}
)
