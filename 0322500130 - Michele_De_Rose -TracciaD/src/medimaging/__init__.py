"""Pacchetto medimaging — Pipeline di classificazione e deployment clinico (Traccia D)."""

from __future__ import annotations

from typing import Any

from .config import PipelineConfig

__all__ = ["PipelineConfig", "run_pipeline"]
__version__ = "1.0.0"


def __getattr__(name: str) -> Any:
    if name == "run_pipeline":
        from .pipeline import run_pipeline

        return run_pipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

