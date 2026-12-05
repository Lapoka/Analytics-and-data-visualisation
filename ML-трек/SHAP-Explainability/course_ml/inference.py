"""End-to-end inference: raw cards -> prepared features -> preprocessor -> model.

A promoted model directory contains run.json, preproc.joblib, model.joblib,
freq_maps.json and the model card, so inference needs no other artefacts.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from . import data as data_mod
from . import train as train_mod
from .core import ROOT, read_json

EXTRA_REQUIRED = ("EntityId", "Правило корреляции SIEM", "Список вредоносных команд")


class CourseModel:
    """Model advisor for one promoted version (threshold included)."""

    def __init__(self, model_dir: Path | str):
        self.dir = Path(model_dir)
        self.run_info = read_json(self.dir / "run.json")
        self.cfg = self.run_info["config"]
        self.preproc = joblib.load(self.dir / "preproc.joblib")
        self.model = joblib.load(self.dir / "model.joblib")
        self.freq_maps = read_json(self.dir / "freq_maps.json")
        self.threshold = float(self.run_info["metrics"]["tau"])
        self.fields = self.cfg["features"]["fields"]

    @classmethod
    def from_registry(cls, name: str, version: int) -> "CourseModel":
        return cls(ROOT / "models" / f"{name}__v{version:03d}")

    def _required_columns(self) -> set[str]:
        need = {k for group in ("categorical", "text", "ip") for k in self.fields.get(group, [])}
        need |= set(EXTRA_REQUIRED)
        for key in ("column", "first_event", "last_event"):
            need.add(self.cfg["dataset"]["time"][key])
        return need

    def check(self, cards: pd.DataFrame) -> None:
        missing = sorted(self._required_columns() - set(cards.columns))
        if missing:
            raise ValueError(f"cards are missing {len(missing)} required columns: {missing[:8]}")

    def predict_proba(self, cards: pd.DataFrame) -> np.ndarray:
        self.check(cards)
        prepared, _, _ = data_mod.prepare(cards, self.cfg)
        for column, source in data_mod.FREQ_FIELDS.items():
            mapping = self.freq_maps.get(source, {})
            prepared[column] = prepared[source].astype(str).map(mapping).fillna(0.0).astype(float)
        frame = train_mod.feature_frame(prepared, self.cfg)
        matrix = self.preproc.transform(frame)
        return self.model.predict_proba(np.asarray(matrix, dtype=np.float32))[:, 1]

    def predict(self, cards: pd.DataFrame, threshold: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        proba = self.predict_proba(cards)
        limit = self.threshold if threshold is None else float(threshold)
        return (proba >= limit).astype(int), proba
