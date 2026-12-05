"""Application logic for the model-advisor prototype (no Taipy imports here)."""
from __future__ import annotations

import os

import course_ml  # noqa: F401  # import order: LightGBM must load before pandas/pyarrow
import numpy as np
import pandas as pd
import plotly.graph_objects as go

from course_ml import data as data_mod
from course_ml import train as train_mod
from course_ml.core import ROOT, read_csv
from course_ml.inference import CourseModel

KEY_FIELDS = ["Наименование", "Пиктограмма IRP", "Критичность", "Конвейер SIEM",
              "Вендор из сием", "Hostname атакующего", "Hostname Цели", "src", "dst",
              "Алерт", "CMDLINE"]


class Advisor:
    """Loads the promoted model, the practice cards and explains one card at a time."""

    SETS = {"fresh": ("cards_practice.csv", "свежие (сентябрь 2025)"),
            "test": ("cards_control.csv", "тест (июнь–август 2025)")}
    POSITIVE_COLOR = "#FF0066"
    NEGATIVE_COLOR = "#0973FF"
    POSITIVE_LABEL = "к инциденту"
    NEGATIVE_LABEL = "к легитимно"
    INCREASING_COLOR = "#D64541"   # вклад вверх: p растёт
    DECREASING_COLOR = "#00B050"   # вклад вниз: p падает
    TOTALS_COLOR = "#55606C"       # база и итог

    def __init__(self, model_name: str = "lgbm_gate1", version: int = 1,
                 set_name: str = "fresh"):
        self.model = CourseModel.from_registry(model_name, version)
        self.mapping = read_csv(self.model.dir / "feature_mapping.csv")
        self.mapping["feature_index"] = self.mapping["feature_index"].astype(int)
        self.threshold = float(self.model.threshold)
        self.load_set(set_name)

    def load_set(self, set_name: str) -> None:
        self.set_name = set_name if set_name in self.SETS else "fresh"
        file_name, _ = self.SETS[self.set_name]
        self.cards = read_csv(ROOT / "course_pack" / file_name)
        self.cards["EntityId"] = self.cards["EntityId"].astype(str)
        self._raw: pd.DataFrame | None = None

    @property
    def raw(self) -> pd.DataFrame:
        if self._raw is None:
            self._raw = pd.read_parquet(ROOT / "course_pack" / "cards_raw.parquet", engine="pyarrow")
            self._raw["EntityId"] = self._raw["EntityId"].astype(str)
        return self._raw

    def teams(self) -> list[str]:
        values = self.cards["team"].astype(str).unique()
        return sorted(values, key=lambda value: int(value) if value.isdigit() else 0)

    def options(self, team: str | None = None) -> list[str]:
        part = self.cards
        if team is not None:
            part = part[part["team"].astype(str) == str(team)]
        return [f"{row.EntityId} · {row.outcome} · p={row.proba:.3f}"
                for row in part.itertuples()]

    @staticmethod
    def entity_id(label: str) -> str:
        return label.split(" · ")[0]

    def _card(self, entity_id: str) -> pd.DataFrame:
        card = self.raw[self.raw["EntityId"] == entity_id].head(1)
        if card.empty:
            raise KeyError(f"card not found: {entity_id}")
        return card

    def _matrix(self, cards: pd.DataFrame) -> np.ndarray:
        prepared, _, _ = data_mod.prepare(cards, self.model.cfg)
        for column, source in data_mod.FREQ_FIELDS.items():
            mapping = self.model.freq_maps.get(source, {})
            prepared[column] = prepared[source].astype(str).map(mapping).fillna(0.0).astype(float)
        frame = train_mod.feature_frame(prepared, self.model.cfg)
        return np.asarray(self.model.preproc.transform(frame), dtype=np.float32)

    @classmethod
    def _chart_palette(cls) -> dict:
        """Цвета фона и шрифта графиков под активную тему."""
        if os.environ.get("IAVD_THEME", "dark").lower() == "light":
            return dict(paper="#FFFFFF", plot="#FFFFFF", font="#1A1C1E",
                        grid="#E4EAF2", zero="#9AA5B1")
        return dict(paper="rgba(0,0,0,0)", plot="rgba(0,0,0,0)", font="#E6EAF2",
                    grid="#2A2F3A", zero="#55606C")

    @classmethod
    def _waterfall_figure(cls, water: pd.DataFrame):
        """Plotly-водопад: рост p — красный, снижение — зелёный, база и итог — серые."""
        palette = cls._chart_palette()
        figure = go.Figure(go.Waterfall(
            x=water["label"], y=water["shap"], measure=water["measure"],
            increasing=dict(marker=dict(color=cls.INCREASING_COLOR)),
            decreasing=dict(marker=dict(color=cls.DECREASING_COLOR)),
            totals=dict(marker=dict(color=cls.TOTALS_COLOR)),
            connector=dict(line=dict(color=palette["grid"])),
        ))
        figure.update_layout(
            margin=dict(l=60, r=30, t=10, b=130), height=460, showlegend=False,
            paper_bgcolor=palette["paper"], plot_bgcolor=palette["plot"],
            font=dict(color=palette["font"]),
            xaxis=dict(gridcolor=palette["grid"], zerolinecolor=palette["zero"]),
            yaxis=dict(gridcolor=palette["grid"], zerolinecolor=palette["zero"]))
        return figure

    @classmethod
    def _top_figure(cls, chart: pd.DataFrame):
        """Горизонтальные вклады: вправо — красный (p растёт), влево — зелёный."""
        palette = cls._chart_palette()
        colors = [cls.INCREASING_COLOR if value > 0 else cls.DECREASING_COLOR
                  for value in chart["shap"]]
        figure = go.Figure(go.Bar(
            x=chart["shap"], y=chart["label"], orientation="h",
            marker=dict(color=colors),
            text=[f"{value:+.2f}" for value in chart["shap"]],
            textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
        ))
        figure.update_layout(
            margin=dict(l=200, r=30, t=10, b=40), height=380, showlegend=False,
            paper_bgcolor=palette["paper"], plot_bgcolor=palette["plot"],
            font=dict(color=palette["font"]),
            xaxis=dict(title="вклад, логарифм шансов", gridcolor=palette["grid"],
                       zeroline=True, zerolinecolor=palette["zero"]),
            yaxis=dict(gridcolor=palette["grid"]))
        return figure

    def explain(self, entity_id: str, threshold: float | None = None, top: int = 10) -> dict:
        limit = self.threshold if threshold is None else float(threshold)
        card = self._card(entity_id)
        matrix = self._matrix(card)
        contrib = self.model.model.predict(matrix, pred_contrib=True)[0]
        values, base = contrib[:-1], float(contrib[-1])
        proba = float(self.model.model.predict_proba(matrix)[0, 1])
        raw_score = float(self.model.model.predict(matrix, raw_score=True)[0])

        by_field = pd.Series(values).groupby(self.mapping["source_column"].to_numpy()).sum()
        table = pd.DataFrame({"field": by_field.index, "shap": by_field.to_numpy().round(4)})
        table["abs"] = table["shap"].abs()
        table = (table.sort_values("abs", ascending=False).drop(columns="abs")
                 .head(top).reset_index(drop=True))
        table["direction"] = np.where(table["shap"] > 0, self.POSITIVE_LABEL, self.NEGATIVE_LABEL)
        chart = table.iloc[::-1].reset_index(drop=True)      # Plotly draws the first row at the bottom
        chart["label"] = chart["field"].map(
            lambda name: name if len(name) <= 26 else name[:25] + "…")

        water_rows = [{"label": "база", "shap": round(base, 4), "measure": "absolute"}]
        for row in table.itertuples():
            label = row.field if len(row.field) <= 14 else row.field[:13] + "…"
            water_rows.append({"label": label, "shap": round(row.shap, 4), "measure": "relative"})
        water_rows.append({"label": "итог", "shap": 0.0, "measure": "total"})
        water = pd.DataFrame(water_rows)

        fields = pd.DataFrame({"field": KEY_FIELDS,
                               "value": [str(card.iloc[0].get(name))[:90] for name in KEY_FIELDS]})
        return {"EntityId": entity_id, "proba": proba, "base": base, "raw_score": raw_score,
                "threshold": limit, "decision": "Инцидент" if proba >= limit else "Легитимно (False Positive)",
                "top": table, "top_chart": chart, "water": water, "fields": fields,
                "water_fig": self._waterfall_figure(water),
                "top_fig": self._top_figure(chart)}
