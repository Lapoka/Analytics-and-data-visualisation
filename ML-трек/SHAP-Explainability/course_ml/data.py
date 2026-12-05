"""Dataset build and feature preparation (raw analyst-level fields).

The module knows the schema of the 2.5 extract, but every *choice* (window,
filters, field lists) comes from configuration.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from .core import ROOT, manifest, sha256_file, write_json, write_parquet

LIST_LEN_SOURCE = [
    "src", "dst", "suser", "duser", "CMDLINE", "Команда", "commandName",
    "processName", "FilePath", "FileName", "objectLinks", "Алерт",
    "Значение Инцидента (группировка)", "Значение Атаки (группировка)",
]

FREQ_FIELDS = {"freq_Наименование": "Наименование", "freq_Вендор": "Вендор из сием"}

IP_RE = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
PRIVATE_RE = re.compile(r"^(10\.|127\.|192\.168\.|172\.(1[6-9]|2\d|3[01])\.)")


def data_root(cfg: dict) -> Path:
    return (ROOT / cfg["defaults"]["paths"]["data_root"]).resolve()


def source_path(cfg: dict) -> Path:
    return data_root(cfg) / cfg["dataset"]["source"]


def parse_json_list(value) -> list[str]:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return []
    if isinstance(value, (list, tuple)):
        return [str(x) for x in value]
    text = str(value).strip()
    if text.startswith("["):
        try:
            arr = json.loads(text)
            return [str(x) for x in arr] if isinstance(arr, list) else [str(arr)]
        except ValueError:
            return [text]
    return [] if text == "" else [text]


def json_to_text(value) -> str | None:
    items = parse_json_list(value)
    if not items:
        return None
    return " ; ".join(items)


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    total = len(text)
    return -sum((n / total) * math.log2(n / total) for n in counts.values())


def ips(value) -> list[str]:
    return IP_RE.findall(str(value)) if value is not None else []


def is_private(ip: str) -> bool:
    return bool(PRIVATE_RE.match(ip))


def to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def _text(value) -> str:
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) else str(value)


def prepare(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Build the analyst-level feature frame, target and creation timestamps."""
    dcfg, fcfg = cfg["dataset"], cfg["features"]
    fields = fcfg["fields"]

    created = pd.to_datetime(df[dcfg["time"]["column"]], format="ISO8601", utc=True)
    first = pd.to_datetime(df[dcfg["time"]["first_event"]], format="ISO8601", utc=True)
    last = pd.to_datetime(df[dcfg["time"]["last_event"]], format="ISO8601", utc=True)
    bad = first < pd.Timestamp("2024-04-12", tz="UTC")
    first, last = first.mask(bad), last.mask(bad)

    out = pd.DataFrame(index=df.index)
    out[dcfg["time"]["column"]] = created
    out["event_duration_s"] = (last - first).dt.total_seconds()
    out["create_lag_s"] = (created - last).dt.total_seconds()
    out["event_age_days"] = (created - first).dt.total_seconds() / 86400.0

    for field in LIST_LEN_SOURCE:
        out[f"len_{field}"] = df[field].map(lambda v: len(parse_json_list(v)))

    for field in fields.get("categorical", []) + fields.get("text", []) + fields.get("ip", []):
        out[field] = df[field].map(json_to_text)

    # ---- derived numeric layer (the feature engineering the NIR recommended) ----
    out["n_rules"] = df["Правило корреляции SIEM"].map(lambda v: float(len(parse_json_list(v))))
    hour, dow = created.dt.hour, created.dt.dayofweek
    out["is_business_hours"] = ((hour >= 8) & (hour < 20) & (dow < 5)).astype(int)
    out["is_night"] = (hour < 6).astype(int)

    alert = out["Алерт"].fillna("")
    out["alert_chars"] = alert.str.len()
    out["alert_words"] = alert.str.count(r"\S+")

    cmd = out["CMDLINE"].fillna("")
    out["cmd_chars"] = cmd.str.len()
    out["cmd_words"] = cmd.str.count(r"\S+")
    out["cmd_entropy"] = cmd.map(shannon_entropy)
    out["cmd_flags"] = cmd.str.split().map(
        lambda ts: float(sum(1 for t in ts if t.startswith("-") or t.startswith("/"))))
    out["cmd_has_url"] = cmd.str.contains(r"https?://", case=False, regex=True).astype(int)
    out["cmd_has_b64"] = cmd.str.contains(r"base64|-enc\b|-encodedcommand", case=False, regex=True).astype(int)
    out["cmd_has_pipe"] = cmd.str.contains(r"\||&&|;", regex=True).astype(int)

    path = out["ProcessPath"].fillna("")
    out["path_depth"] = path.str.count(r"\\")
    out["path_in_temp"] = path.str.lower().str.contains(r"\\temp\\|\\tmp\\|\\appdata\\", regex=True).astype(int)

    src, dst = out["src"], out["dst"]
    out["ip_count_src"] = src.map(lambda v: float(len(ips(v))))
    out["ip_count_dst"] = dst.map(lambda v: float(len(ips(v))))
    out["src_is_private"] = src.map(
        lambda v: float(np.mean([is_private(i) for i in ips(v)])) if ips(v) else np.nan)
    out["dst_is_private"] = dst.map(
        lambda v: float(np.mean([is_private(i) for i in ips(v)])) if ips(v) else np.nan)
    out["dst_external_count"] = dst.map(lambda v: float(sum(0 if is_private(i) else 1 for i in ips(v))))

    host = out["Hostname Цели"].fillna("")
    out["host_depth"] = host.str.count(r"\\")
    out["host_is_server"] = host.str.lower().str.contains(r"srv|^dc-|^dc\d", regex=True).astype(int)

    out["has_suser"] = df["suser"].notna().astype(int)
    out["has_duser"] = df["duser"].notna().astype(int)
    out["has_malicious"] = df["Список вредоносных команд"].map(
        lambda v: float(len(parse_json_list(v)) > 0))

    for name, source in FREQ_FIELDS.items():                 # window-level; re-fitted on train in train.py
        share = out[source].astype(str).value_counts(normalize=True)
        out[name] = out[source].astype(str).map(share).astype(float)

    target = dcfg["target"]
    y = df[target["column"]].eq(target["positive"]).astype(int)
    return out, y, created


def build(cfg: dict, out_dir: Path) -> dict:
    """Filter the source extract, write the versioned dataset + card + manifest."""
    dcfg = cfg["dataset"]
    src = source_path(cfg)
    if not src.exists():
        raise FileNotFoundError(f"source dataset not found: {src}")

    df = pd.read_parquet(src, engine="pyarrow")
    verdict = df[dcfg["target"]["column"]]
    mask = verdict.isin(dcfg["filters"]["verdict_in"])
    if dcfg["filters"].get("rule_not_null"):
        mask &= df["Правило корреляции SIEM"].notna()
    for vendor in dcfg["filters"].get("vendor_not_in", []) or []:
        mask &= ~df["Вендор из сием"].eq(vendor)

    created = pd.to_datetime(df[dcfg["time"]["column"]], format="ISO8601", utc=True)
    start = pd.Timestamp(dcfg["window"]["from"], tz="UTC")
    stop = pd.Timestamp(dcfg["window"]["to"], tz="UTC") + pd.Timedelta(days=1)
    mask &= (created >= start) & (created < stop)

    out = df[mask].copy()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_file = out_dir / "data.parquet"
    write_parquet(data_file, out)

    used: set[str] = set()
    for group in cfg["features"]["fields"].values():
        used.update(group)
    fill = {col: round(float(out[col].notna().mean()), 4)
            for col in sorted(used) if col in out.columns}

    y = out[dcfg["target"]["column"]].eq(dcfg["target"]["positive"])
    months = pd.to_datetime(out[dcfg["time"]["column"]], format="ISO8601", utc=True).dt.strftime("%Y-%m")
    stats = {
        "source": str(src), "source_sha256": sha256_file(src), "source_rows": int(len(df)),
        "rows": int(len(out)), "positives": int(y.sum()), "positive_share": round(float(y.mean()), 4),
        "window": dcfg["window"], "filters": dcfg["filters"],
        "months": {k: int(v) for k, v in months.value_counts().sort_index().items()},
        "fill_rates": fill,
    }
    write_json(out_dir / "stats.json", stats)

    lines = [f"# Dataset card: {dcfg['name']} (v{dcfg.get('version', 1)})", ""]
    lines += [f"- Источник: `{dcfg['source']}` (sha256 `{stats['source_sha256'][:16]}…`)",
              f"- Окно: {dcfg['window']['from']} … {dcfg['window']['to']}",
              f"- Фильтры: {dcfg['filters']}",
              f"- Строк: **{stats['rows']:,}**, инцидентов: **{stats['positives']:,}** "
              f"({stats['positive_share']:.3f})",
              f"- Месяцы: {stats['months']}",
              "", "## Заполняемость используемых полей", "", "| Поле | Доля заполнения |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in sorted(fill.items(), key=lambda kv: -kv[1])]
    (out_dir / "card.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    files = [data_file, out_dir / "stats.json", out_dir / "card.md"]
    write_json(out_dir / "manifest.json", manifest(files, out_dir))
    return stats
