"""Self-check of the course model on control cards (run r20261101-0856_exp_001_baseline_c1de67ab).

Usage:  python predict_demo.py
Dataset: ds_2025-06_2025-08__v001

The script switches to the project venv (.venv) when the current interpreter has no
course dependencies, so it is safe to start it with any Python.

IMPORTANT (Windows): `course_ml` must be imported before pandas/pyarrow,
otherwise LightGBM cannot load its model (access violation in the native DLL).
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]      # корень проекта (архива)
VENV_PY = ROOT_DIR / ".venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
REEXEC_ENV = "IAVD_PREDICT_DEMO_REEXEC"


def _ensure_project_env() -> None:
    """Перезапускает скрипт интерпретатором .venv, если в текущем нет зависимостей."""
    missing = [name for name in ("pandas", "pyarrow", "joblib", "sklearn", "lightgbm")
               if importlib.util.find_spec(name) is None]
    if not missing:
        return
    names = ", ".join(missing)
    current = Path(sys.executable).resolve()
    if os.environ.get(REEXEC_ENV) != "1" and VENV_PY.is_file() and VENV_PY.resolve() != current:
        print("predict_demo: в " + str(current) + " нет: " + names)
        print("перезапуск интерпретатором окружения курса: " + str(VENV_PY), flush=True)
        env = os.environ.copy()
        env[REEXEC_ENV] = "1"
        raise SystemExit(subprocess.call([str(VENV_PY), str(Path(__file__).resolve()),
                                          *sys.argv[1:]], cwd=str(ROOT_DIR), env=env))
    print("predict_demo: в текущем Python нет: " + names, file=sys.stderr)
    print("Создайте окружение один раз из корня архива:", file=sys.stderr)
    print("    poetry install   # или: powershell -ExecutionPolicy Bypass -File bootstrap.ps1",
          file=sys.stderr)
    print("Затем запускайте так:", file=sys.stderr)
    print("    .venv\\Scripts\\python.exe models\\lgbm_gate1__v001\\predict_demo.py",
          file=sys.stderr)
    raise SystemExit(2)


_ensure_project_env()

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import course_ml  # noqa: F401  # must stay above pandas: loads LightGBM first
import pandas as pd

from course_ml.core import ROOT
from course_ml.inference import CourseModel

HERE = Path(__file__).resolve().parent
DATASET = (ROOT / "datasets/ds_2025-06_2025-08__v001/data.parquet").resolve()
FALLBACK = ROOT / "course_pack" / "cards_raw.parquet"   # комплект без датасета


def main() -> int:
    reference = pd.read_csv(HERE / "control_cards.csv", sep=";", encoding="utf-8-sig")
    reference["EntityId"] = reference["EntityId"].astype(str)

    # Windows: load the LightGBM model BEFORE any pyarrow import (see model_card.md).
    model = CourseModel(HERE)

    source = DATASET if DATASET.exists() else FALLBACK
    if not source.exists():
        print(f"cards not found: {DATASET} (и резервный {FALLBACK})", file=sys.stderr)
        return 2
    cards = pd.read_parquet(source, engine="pyarrow")
    cards = cards[cards["EntityId"].astype(str).isin(reference["EntityId"].astype(str))]
    if cards.empty:
        print(f"control cards not found in {source}", file=sys.stderr)
        return 2

    proba = model.predict_proba(cards)
    result = pd.DataFrame({"EntityId": cards["EntityId"].astype(str).to_numpy(),
                           "proba": proba}).merge(reference, on="EntityId", how="left")
    result["delta"] = (result["proba"] - result["expected_proba"]).abs()
    print(result[["EntityId", "proba", "expected_proba", "delta", "note"]].to_string(index=False))
    bad = result[result["delta"] > 1e-4]
    if len(bad):
        print(f"MISMATCH: {len(bad)} cards", file=sys.stderr)
        return 1
    print(f"OK: {len(result)} control cards reproduced (threshold {model.threshold:.4f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
