"""Feature building: transformers, column transformer, mapping and the gate.

Custom transformers are deliberately small and explicit so that students can read
what happens to each field.
"""
from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler, OneHotEncoder, QuantileTransformer


class RareCategoryGrouper(BaseEstimator, TransformerMixin):
    """Replace categories below `threshold` frequency with a single 'rare' token."""

    def __init__(self, threshold: float = 0.001):
        self.threshold = threshold

    def fit(self, X, y=None):
        values = np.asarray(X).ravel().astype(str)
        uniq, counts = np.unique(values, return_counts=True)
        freq = counts / len(values)
        self.rare_categories_ = set(uniq[freq < self.threshold])
        return self

    def transform(self, X):
        arr = np.asarray(X).ravel().astype(object)
        return np.array(["rare" if v in self.rare_categories_ else v for v in arr]).reshape(-1, 1)


class DateTimeFeatures(BaseEstimator, TransformerMixin):
    """Split one timestamp column into calendar parts (config decides which)."""

    def __init__(self, keep: Iterable[str] = ("hour", "dayofweek", "weekend")):
        self.keep = tuple(keep)

    def fit(self, X, y=None):
        frame = pd.DataFrame(X)
        self.n_features_in_ = int(frame.shape[1])
        return self

    def transform(self, X):
        frame = pd.DataFrame(X).copy()
        col = frame.columns[0]
        ts = pd.to_datetime(frame[col], errors="coerce", format="ISO8601", utc=True)
        parts = {
            "hour": ts.dt.hour,
            "dayofweek": ts.dt.dayofweek,
            "month": ts.dt.month,
            "weekend": ts.dt.dayofweek.isin([5, 6]).astype(float),
        }
        out = np.column_stack([parts[name].to_numpy(dtype=float) for name in self.keep])
        return out


def split_ip_and_dns(value) -> str:
    """'10.1.2.3|src ; host.lan|dst' -> 'octet0_10 octet1_1 ... host lan role_src role_dst'."""
    text = "" if value is None else str(value)
    parts = re.split(r" ; |[,\s|]+", text)
    tokens: list[str] = []
    for raw in parts:
        token = raw.strip()
        if not token:
            continue
        if token in ("src", "dst"):
            tokens.append(f"role_{token}")
            continue
        if re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", token):
            tokens.extend(f"octet{i}_{p}" for i, p in enumerate(token.split(".")))
        else:
            domain = token.replace("\\", ".").strip(".")
            tokens.extend(t for t in domain.split(".") if t)
    return " ".join(tokens)


def _flatten(x):
    return np.asarray(x).ravel()


def _to_str(x):
    frame = pd.DataFrame(x)
    return frame.where(frame.isna(), frame.astype(str)).to_numpy(dtype=object)


def _to_str_flat(x):
    if isinstance(x, (pd.DataFrame, pd.Series)):
        return x.squeeze().astype(str).tolist()
    return [str(i) for i in np.asarray(x).ravel()]


def _tokenize_ips(x):
    arr = np.asarray(x)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return np.array([split_ip_and_dns(v[0] if np.ndim(v) else v) for v in arr]).reshape(-1, 1)


def numeric_columns(cfg: dict) -> list[str]:
    fields = cfg["features"]["fields"]
    return list(dict.fromkeys(fields.get("numeric_base", []) + fields.get("numeric_len", [])
                              + fields.get("derived", [])))


def _text_pipe(cfg: dict) -> Pipeline:
    p = cfg["features"]["params"]
    return Pipeline([
        ("to_str", FunctionTransformer(_to_str, validate=False)),
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing", keep_empty_features=True)),
        ("flatten", FunctionTransformer(_to_str_flat, validate=False)),
        ("tfidf", TfidfVectorizer(max_features=p["tfidf"]["max_features"],
                                  min_df=p["tfidf"]["min_df"],
                                  token_pattern=p["tfidf"]["token_pattern"])),
    ])


def _cat_pipe(cfg: dict) -> Pipeline:
    p = cfg["features"]["params"]
    return Pipeline([
        ("to_str", FunctionTransformer(_to_str, validate=False)),
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing", keep_empty_features=True)),
        ("rare", RareCategoryGrouper(threshold=p["rare_threshold"])),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])


def _ip_pipe(cfg: dict) -> Pipeline:
    p = cfg["features"]["params"]
    return Pipeline([
        ("to_str", FunctionTransformer(_to_str, validate=False)),
        ("imputer", SimpleImputer(strategy="constant", fill_value="missing", keep_empty_features=True)),
        ("tokens", FunctionTransformer(_tokenize_ips, validate=False)),
        ("flatten", FunctionTransformer(_flatten, validate=False)),
        ("tfidf", TfidfVectorizer(max_features=p["tfidf"]["max_features"],
                                  min_df=p["tfidf"]["min_df"],
                                  token_pattern=p["tfidf"]["ip_token_pattern"])),
        ("pca", PCA(n_components=p["pca"]["n_components"], random_state=42)),
    ])


def build_preprocessor(cfg: dict) -> ColumnTransformer:
    fields = cfg["features"]["fields"]
    steps = cfg["preprocess"]["steps"]
    transformers: list[tuple] = []

    if steps.get("datetime", {}).get("enabled", True):
        keep = cfg["dataset"]["time"].get("keep", ["hour", "dayofweek", "weekend"])
        transformers.append(("datetime", Pipeline([("parts", DateTimeFeatures(keep=keep))]),
                             [cfg["dataset"]["time"]["column"]]))

    transformers.append(("numeric", Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scale", QuantileTransformer(n_quantiles=cfg["features"]["params"]["quantile_n"],
                                      output_distribution=steps["numeric"].get("output_distribution", "uniform"))),
    ]), numeric_columns(cfg)))

    for field in fields.get("text", []):
        transformers.append((f"text_{field}", _text_pipe(cfg), [field]))
    for field in fields.get("categorical", []):
        transformers.append((f"cat_{field}", _cat_pipe(cfg), [field]))
    for field in fields.get("ip", []):
        transformers.append((f"ip_{field}", _ip_pipe(cfg), [field]))

    return ColumnTransformer(transformers, sparse_threshold=0, verbose_feature_names_out=False)


def _step_names(trans, n: int) -> list[str] | None:
    steps = [s for _, s in trans.steps] if hasattr(trans, "steps") else [trans]
    try:
        names = [re.sub(r"^x\d+_", "", str(f)) for f in steps[-1].get_feature_names_out()]
        if len(names) == n and not all(re.fullmatch(r"x\d+", f) for f in names):
            return names
    except Exception:
        pass
    for step in reversed(steps):
        names = getattr(step, "feature_names_in_", None)
        if names is not None and len(names) == n:
            return [str(f) for f in names]
    return None


def feature_mapping(preprocessor: ColumnTransformer, cfg: dict) -> pd.DataFrame:
    """model column index -> readable feature name -> source analyst field."""
    rows: list[dict] = []
    keep = cfg["dataset"]["time"].get("keep", ["hour", "dayofweek", "weekend"])
    for name, trans, cols in preprocessor.transformers_:
        if name not in preprocessor.output_indices_:
            continue
        idx = preprocessor.output_indices_[name]
        n = idx.stop - idx.start
        if n == 0:
            continue
        cols = list(cols)
        if name == "datetime":
            inner = [str(k) for k in keep][:n]
            src = [cols[0]] * n
        elif len(cols) == 1:
            inner = _step_names(trans, n) or [str(i) for i in range(n)]
            src = cols * n
        elif n % len(cols) == 0:
            inner = _step_names(trans, n) or [str(i) for i in range(n)]
            src = [c for c in cols for _ in range(n // len(cols))]
        else:
            inner = _step_names(trans, n) or [str(i) for i in range(n)]
            src = [name] * n
        last_step = type(trans.steps[-1][1] if hasattr(trans, "steps") else trans).__name__
        for k, (source, feature) in enumerate(zip(src, inner)):
            rows.append({"feature_index": idx.start + k,
                         "feature": feature if feature == source else f"{source}: {feature}",
                         "source_column": source, "transformer": name, "last_step": last_step})
    return pd.DataFrame(rows).sort_values("feature_index").reset_index(drop=True)


def _psi(p: np.ndarray, q: np.ndarray, eps: float = 1e-6) -> float:
    p = np.clip(np.asarray(p, dtype=float), eps, None)
    q = np.clip(np.asarray(q, dtype=float), eps, None)
    return float(np.sum((q - p) * np.log(q / p)))


def _psi_categorical(a: pd.Series, b: pd.Series, top: int = 20) -> float:
    """PSI on the top categories + 'other' (raw PSI explodes for high cardinality)."""
    va = a.astype(str).value_counts(normalize=True)
    vb = b.astype(str).value_counts(normalize=True)
    keep = list(dict.fromkeys(list(va.head(top).index) + list(vb.head(top).index)))
    pa = [va.get(k, 0.0) for k in keep] + [max(0.0, 1.0 - float(va.head(top).sum()))]
    pb = [vb.get(k, 0.0) for k in keep] + [max(0.0, 1.0 - float(vb.head(top).sum()))]
    return _psi(np.array(pa), np.array(pb))


def _psi_numeric(a: pd.Series, b: pd.Series, ref: pd.Series) -> float:
    edges = np.unique(np.nanquantile(ref.dropna().to_numpy(dtype=float), np.linspace(0, 1, 11)))
    if len(edges) < 3:
        return float("nan")
    pa = pd.cut(a, bins=edges, include_lowest=True).value_counts(normalize=True, sort=False)
    pb = pd.cut(b, bins=edges, include_lowest=True).value_counts(normalize=True, sort=False)
    idx = pa.index.union(pb.index)
    return _psi(pa.reindex(idx, fill_value=0).to_numpy(), pb.reindex(idx, fill_value=0).to_numpy())


def _psi_presence(a: pd.Series, b: pd.Series) -> float:
    pa = float(a.notna().mean())
    pb = float(b.notna().mean())
    return _psi(np.array([pa, 1 - pa]), np.array([pb, 1 - pb]))


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    table = pd.crosstab(a.astype(str), b.astype(str))
    if table.shape[0] < 2 or table.shape[1] < 2:
        return float("nan")
    chi2 = chi2_contingency(table.values)[0]
    n = table.values.sum()
    return float(np.sqrt(chi2 / (n * (min(table.shape) - 1))))


def determinism(a: pd.Series, b: pd.Series) -> float:
    """Weighted modal share of b inside a: 1.0 means b is a function of a."""
    table = pd.crosstab(a.astype(str), b.astype(str))
    if table.empty:
        return float("nan")
    return float(table.max(axis=1).sum() / table.values.sum())


def gate_report(prepared: pd.DataFrame, created: pd.Series, cfg: dict,
                sample: int = 50000) -> pd.DataFrame:
    """Pre-model quality gate: fill, constancy, monthly drift, redundancy."""
    fcfg = cfg["features"]
    gate = fcfg["gate"]
    months = created.dt.strftime("%Y-%m")
    labels = sorted(months.unique())
    first_mask, last_mask = months.eq(labels[0]), months.eq(labels[-1])

    if len(prepared) > sample:
        prepared = prepared.sample(sample, random_state=42)
        first_mask, last_mask = first_mask.loc[prepared.index], last_mask.loc[prepared.index]

    rows: list[dict] = []
    kept_categorical: list[tuple[str, pd.Series]] = []

    for group in ("categorical", "text", "ip", "numeric_base", "numeric_len", "derived"):
        for field in fcfg["fields"].get(group, []):
            if field not in prepared.columns:
                continue
            series = prepared[field]
            fill = float(series.notna().mean())

            if group == "categorical":
                dominant = float(series.astype(str).value_counts(normalize=True).iloc[0])
                psi = _psi_categorical(series[first_mask], series[last_mask])
            elif group in ("text", "ip"):
                dominant = float("nan")
                psi = _psi_presence(series[first_mask], series[last_mask])
            else:
                dominant = float(series.value_counts(normalize=True).iloc[0]) if series.notna().any() else float("nan")
                psi = _psi_numeric(series[first_mask], series[last_mask], series)

            v_max, partner = float("nan"), ""
            det_self = det_prev = float("nan")
            if group == "categorical" and 2 <= series.nunique() <= 200:
                for prev_field, prev_series in kept_categorical:
                    value = cramers_v(series, prev_series)
                    if not np.isnan(value) and (np.isnan(v_max) or value > v_max):
                        v_max, partner = value, prev_field
                        det_self = determinism(series, prev_series)
                        det_prev = determinism(prev_series, series)

            fill_min = gate.get("fill_min_text", 0.10) if group in ("text", "ip") else gate["fill_min"]
            if fill < fill_min:
                decision, reason = "exclude", f"low_fill ({fill:.2f} < {fill_min})"
            elif not np.isnan(v_max) and v_max > gate["v_max"]:
                if det_self >= 0.99 and det_prev >= 0.99:
                    decision, reason = "exclude", f"duplicate of {partner} (V={v_max:.3f}, both deterministic)"
                else:
                    decision, reason = "warn", (f"redundant with {partner} "
                                                f"(V={v_max:.3f}, det={det_self:.2f}/{det_prev:.2f})")
            elif not np.isnan(dominant) and dominant > gate["dominant_share_max"]:
                decision, reason = "exclude", f"near_constant ({dominant:.3f})"
            elif not np.isnan(psi) and psi > gate["drift_max"]:
                decision, reason = "warn", f"drift within window (PSI={psi:.3f})"
            else:
                decision, reason = "keep", ""

            if group == "categorical" and decision != "exclude":
                kept_categorical.append((field, series))

            rows.append({"field": field, "group": group, "fill": round(fill, 4),
                         "dominant": None if np.isnan(dominant) else round(dominant, 4),
                         "psi": None if np.isnan(psi) else round(psi, 4),
                         "v_max": None if np.isnan(v_max) else round(v_max, 4),
                         "v_with": partner,
                         "det_self": None if np.isnan(det_self) else round(det_self, 4),
                         "det_prev": None if np.isnan(det_prev) else round(det_prev, 4),
                         "decision": decision, "reason": reason})

    return pd.DataFrame(rows)