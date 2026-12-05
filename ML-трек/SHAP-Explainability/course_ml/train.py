"""Training pipeline: stratified split, preprocessing, LGBM, metrics, SHAP, run.json."""
from __future__ import annotations

import datetime as dt
import shutil
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, confusion_matrix, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from . import data as data_mod
from .core import (ROOT, copy_tree, env_lock, manifest, require_absent, sha256_file,
                   sha256_json, write_csv, write_json, write_parquet)
from .features import build_preprocessor, feature_mapping, numeric_columns


# ------------------------------------------------------------------ split / frame
def make_split(prepared: pd.DataFrame, y: pd.Series, created: pd.Series, cfg: dict) -> dict:
    split_cfg = cfg["experiment"]["split"]
    seed = int(split_cfg.get("seed", 42))
    ratios = split_cfg.get("ratios", [0.70, 0.15, 0.15])
    idx = prepared.index.to_numpy()

    if split_cfg.get("strategy") == "time":
        order = np.argsort(created.to_numpy())
        idx_sorted = idx[order]
        n = len(idx_sorted)
        n_train = int(round(ratios[0] * n))
        n_val = int(round(ratios[1] * n))
        return {"train": np.sort(idx_sorted[:n_train]),
                "val": np.sort(idx_sorted[n_train:n_train + n_val]),
                "test": np.sort(idx_sorted[n_train + n_val:])}

    keys = created.dt.strftime("%Y-%m") + "_" + y.astype(str)
    holdout = ratios[1] + ratios[2]
    idx_train, idx_rest = train_test_split(idx, test_size=holdout, random_state=seed, stratify=keys)
    rest_share = ratios[2] / holdout
    idx_val, idx_test = train_test_split(idx_rest, test_size=rest_share, random_state=seed,
                                         stratify=keys.loc[idx_rest])
    return {"train": np.sort(idx_train), "val": np.sort(idx_val), "test": np.sort(idx_test)}


def add_freq_features(prepared: pd.DataFrame, parts: dict, cfg: dict) -> dict:
    """Frequency encoding fitted on train only; returns the maps for inference."""
    maps: dict[str, dict[str, float]] = {}
    for new_col, source in data_mod.FREQ_FIELDS.items():
        if new_col not in prepared.columns:
            continue
        share = prepared.loc[parts["train"], source].astype(str).value_counts(normalize=True)
        maps[source] = {str(k): float(v) for k, v in share.items()}
        prepared[new_col] = prepared[source].astype(str).map(share).astype(float)
    return maps


def feature_frame(prepared: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    dcfg, fcfg = cfg["dataset"], cfg["features"]
    cols = ([dcfg["time"]["column"]]
            + fcfg["fields"].get("categorical", [])
            + fcfg["fields"].get("text", [])
            + fcfg["fields"].get("ip", [])
            + numeric_columns(cfg))
    cols = list(dict.fromkeys([c for c in cols if c in prepared.columns]))
    return prepared[cols]


# ------------------------------------------------------------------ metrics / model
def metrics_row(y_true, proba, threshold: float, source: str) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"split": source, "threshold": round(float(threshold), 4),
            "rows": int(len(y_true)), "positive_share": round(float(np.mean(y_true)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
            "pr_auc": round(float(average_precision_score(y_true, proba)), 4),
            "f2": round(float(fbeta_score(y_true, pred, beta=2, zero_division=0)), 4),
            "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
            "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
            "fp_closed_share": round(float(tn / max(tn + fp, 1)), 4)}


def best_f2_threshold(y_val, proba_val) -> float:
    precision, recall, thresholds = precision_recall_curve(y_val, proba_val)
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    return float(thresholds[int(np.argmax(f2[:-1]))])


def shap_by_source(model, X_sample: np.ndarray, mapping: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    contrib = model.predict(X_sample, pred_contrib=True)
    shap_values, base = contrib[:, :-1], contrib[:, -1]
    raw = model.predict(X_sample, raw_score=True)
    additivity = float(np.max(np.abs(base + shap_values.sum(axis=1) - raw)))

    by_source = pd.DataFrame(shap_values, columns=mapping["source_column"].to_numpy())
    by_source = by_source.T.groupby(level=0, sort=False).sum().T
    importance = pd.DataFrame({
        "source_column": by_source.columns,
        "mean_abs_shap": by_source.abs().mean().to_numpy(),
        "std_shap": by_source.std().to_numpy(),
        "mean_shap": by_source.mean().to_numpy(),
    })
    importance["share"] = importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()
    importance = importance.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)
    importance.insert(0, "rank", np.arange(1, len(importance) + 1))
    return importance, additivity


def run(cfg: dict, sources: list[dict], dataset_dir: Path | None = None) -> dict:
    """Execute one experiment end-to-end and write an immutable run directory."""
    started = time.time()
    dcfg = cfg["dataset"]
    dataset_dir = dataset_dir or (ROOT / cfg["defaults"]["paths"]["datasets_dir"]
                                  / f"{dcfg['name']}__v{int(dcfg.get('version', 1)):03d}")
    data_file = dataset_dir / "data.parquet"
    if not data_file.exists():
        raise FileNotFoundError(f"dataset artefact not found: {data_file} (run `dataset build` first)")

    exp_name = cfg["experiment"]["experiment"]
    run_id = f"r{dt.datetime.now():%Y%m%d-%H%M}_{exp_name}_{cfg['config_sha256'][:8].lower()}"
    run_dir = ROOT / cfg["defaults"]["paths"]["runs_dir"] / run_id
    require_absent(run_dir)
    run_dir.mkdir(parents=True)
    write_json(run_dir / "run.json", {"run_id": run_id, "status": "running",
                                      "created": dt.datetime.now().astimezone().isoformat(timespec="seconds")})

    df = pd.read_parquet(data_file, engine="pyarrow")
    prepared, y, created = data_mod.prepare(df, cfg)
    parts = make_split(prepared, y, created, cfg)
    freq_maps = add_freq_features(prepared, parts, cfg)
    X = feature_frame(prepared, cfg)

    preproc = build_preprocessor(cfg)
    X_train = preproc.fit_transform(X.loc[parts["train"]])
    X_val = preproc.transform(X.loc[parts["val"]])
    X_test = preproc.transform(X.loc[parts["test"]])
    mapping = feature_mapping(preproc, cfg)
    if len(mapping) != X_train.shape[1]:
        raise RuntimeError(f"mapping rows {len(mapping)} != features {X_train.shape[1]}")

    import lightgbm as lgb
    params = dict(cfg["model"]["params"])
    model = lgb.LGBMClassifier(**params)
    model.fit(np.asarray(X_train, dtype=np.float32), y.loc[parts["train"]].to_numpy())

    proba_val = model.predict_proba(np.asarray(X_val, dtype=np.float32))[:, 1]
    proba_test = model.predict_proba(np.asarray(X_test, dtype=np.float32))[:, 1]
    y_val, y_test = y.loc[parts["val"]].to_numpy(), y.loc[parts["test"]].to_numpy()
    tau = best_f2_threshold(y_val, proba_val)

    metrics = [metrics_row(y_val, proba_val, tau, "val@tau"),
               metrics_row(y_test, proba_test, tau, "test@tau"),
               metrics_row(y_test, proba_test, 0.5, "test@0.5")]

    outcome = np.select(
        [(y_test == 1) & (proba_test >= tau), (y_test == 0) & (proba_test >= tau),
         (y_test == 1) & (proba_test < tau)],
        ["TP", "FP", "FN"], "TN")
    cards = pd.DataFrame({
        "EntityId": df.loc[parts["test"], "EntityId"].to_numpy(),
        "created": created.loc[parts["test"]].astype(str).to_numpy(),
        "y_true": y_test,
        "proba": np.round(proba_test, 6),
        "outcome": outcome,
    }).sort_values("proba", ascending=False)
    write_csv(run_dir / "cards_test.csv", cards)

    rng = np.random.default_rng(42)
    k = min(int(cfg["experiment"]["explain"].get("shap_sample", 2000)), len(X_test))
    sample_idx = rng.choice(len(X_test), k, replace=False)
    importance, additivity = shap_by_source(model, np.asarray(X_test[sample_idx], dtype=np.float32), mapping)

    joblib.dump(preproc, run_dir / "preproc.joblib")
    joblib.dump(model, run_dir / "model.joblib")
    write_json(run_dir / "freq_maps.json", freq_maps)
    write_json(run_dir / "metrics.json", {"threshold": tau, "rows": metrics,
                                          "features": int(X_train.shape[1])})
    write_csv(run_dir / "importance.csv", importance)
    write_csv(run_dir / "feature_mapping.csv", mapping)
    write_json(run_dir / "env.lock.json", env_lock())

    copy_tree(ROOT / "course_ml", run_dir / "code")
    for yaml_file in sorted((ROOT / "configs").rglob("*.yaml")):
        target = run_dir / "configs" / yaml_file.relative_to(ROOT / "configs")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(yaml_file, target)

    months = created.dt.strftime("%Y-%m")
    split_info = {}
    for name, idx in parts.items():
        split_info[name] = {
            "rows": int(len(idx)), "positives": int(y.loc[idx].sum()),
            "positive_share": round(float(y.loc[idx].mean()), 4),
            "from": str(created.loc[idx].min()), "to": str(created.loc[idx].max()),
            "months": {m: int(c) for m, c in months.loc[idx].value_counts().sort_index().items()},
        }

    files = [p for p in run_dir.rglob("*")
             if p.is_file() and p.name not in ("run.json", "manifest.json")]
    run_manifest = manifest(files, run_dir)
    write_json(run_dir / "manifest.json", run_manifest)

    primary = metrics[1]
    run_info = {
        "run_id": run_id,
        "created": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "experiment": exp_name,
        "hypothesis": cfg["experiment"].get("hypothesis", "").strip(),
        "success_criteria": cfg["experiment"].get("success_criteria", {}),
        "decision": None,
        "inputs": {"dataset_id": f"{dcfg['name']}__v{int(dcfg.get('version', 1)):03d}",
                   "dataset_sha256": sha256_file(data_file),
                   "config_sources": sources},
        "config": cfg,
        "config_sha256": cfg["config_sha256"],
        "splits": split_info,
        "checks": {"n_features": int(X_train.shape[1]),
                   "shap_additivity_max": additivity,
                   "shap_rows": int(k)},
        "metrics": {"tau": tau, "test": primary},
        "outputs": {"preproc": "preproc.joblib", "model": "model.joblib",
                    "metrics": "metrics.json", "importance": "importance.csv",
                    "mapping": "feature_mapping.csv"},
        "manifest_sha256": run_manifest["tree_sha256"],
        "status": "ok",
        "duration_s": round(time.time() - started, 1),
    }
    write_json(run_dir / "run.json", run_info)
    return run_info