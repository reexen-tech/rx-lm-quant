"""Reusable artifact and execution layout for one quantization task."""

from __future__ import annotations

import datetime
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


@dataclass(frozen=True)
class ExecutionLayout:
    execution_id: str
    root: Path

    @property
    def logs(self) -> Path:
        return self.root / "logs"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=False)
        self.logs.mkdir()
        self.reports.mkdir()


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
    def executions(self) -> Path:
        return self.root / "executions"

    def method_staging(self, method: str) -> Path:
        return self.staging / f"01-{method}"

    def create_execution(self) -> ExecutionLayout:
        timestamp = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y%m%dT%H%M%S%fZ"
        )
        execution_id = f"{timestamp}-{uuid.uuid4().hex[:8]}"
        execution = ExecutionLayout(execution_id, self.executions / execution_id)
        execution.ensure()
        return execution

    def ensure(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        for directory in (
            self.gguf,
            self.calibration,
            self.staging,
            self.executions,
        ):
            directory.mkdir(exist_ok=True)
