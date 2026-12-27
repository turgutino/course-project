"""Run configuration (TOML). Example: see configs/lrb_gpt5.toml."""
import tomllib
from dataclasses import dataclass, field


@dataclass
class Config:
    compact: str
    features: str
    cheap: str = "Qwen3-8B"
    expensive: str = "gpt-5"
    tolerances: list = field(default_factory=lambda: [0.01, 0.02, 0.05])
    seeds: list = field(default_factory=lambda: [0, 1, 2, 3, 4])
    outer_folds: int = 5
    inner_folds: int = 4
    min_calibration_queries: int = 400

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            raw = tomllib.load(f)
        unknown = set(raw) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**raw)
