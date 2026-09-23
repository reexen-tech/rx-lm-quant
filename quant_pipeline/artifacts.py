"""Output artifact layout for one quantization run."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class OutputLayout:
    root: Path

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "OutputLayout":
        return cls(Path(config["experiment"]["output_dir"]).resolve())

    @property
    def gguf(self) -> Path:
        return self.root / "gguf"

    @property
    def calibration(self) -> Path:
        return self.root / "calibration"

    @property
    def staging(self) -> Path:
        return self.root / "staging"

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def method_staging(self, method: str) -> Path:
        return self.staging / f"{method}-hf"

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for directory in (
            self.gguf,
            self.calibration,
            self.staging,
            self.logs,
            self.reports,
        ):
            directory.mkdir(exist_ok=True)
