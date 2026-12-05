"""Core helpers: hashing, atomic IO, configuration resolution.

Design rules:
* run.json is the source of truth; registries are derived indices;
* every artefact is written atomically (temp file + os.replace);
* configuration is fully resolved and hashed before a run starts.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent          # archive root
CONFIGS = ROOT / "configs"


# --------------------------------------------------------------------------- hash
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def sha256_file(path: Path | str) -> str:
    return sha256_bytes(Path(path).read_bytes())


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return sha256_bytes(payload.encode("utf-8"))


def tree_sha256(paths: Iterable[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(Path(x) for x in paths):
        h.update(str(p.name).encode("utf-8"))
        h.update(p.read_bytes())
    return h.hexdigest().upper()


# --------------------------------------------------------------------------- io
def atomic_write_bytes(path: Path | str, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".__tmp_")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def atomic_write_text(path: Path | str, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def write_json(path: Path | str, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path | str) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_csv(path: Path | str, df: pd.DataFrame, sep: str = ";", encoding: str = "utf-8-sig") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = df.to_csv(index=False, sep=sep).encode(encoding)
    atomic_write_bytes(path, buf)


def read_csv(path: Path | str, sep: str = ";", encoding: str = "utf-8-sig") -> pd.DataFrame:
    return pd.read_csv(path, sep=sep, encoding=encoding)


def write_parquet(path: Path | str, df: pd.DataFrame, compression: str = "zstd", version: str = "2.6") -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".__tmp_", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp, engine="pyarrow", compression=compression, version=version,
                      index=False, use_deprecated_int96_timestamps=False)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def read_parquet(path: Path | str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=columns, engine="pyarrow")


def ensure_dir(path: Path | str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def require_absent(path: Path | str) -> None:
    if Path(path).exists():
        raise FileExistsError(f"path already exists, version bumped? {path}")


def copy_tree(src: Path, dst: Path, pattern: str = "*.py") -> list[Path]:
    copied = []
    for f in sorted(Path(src).rglob(pattern)):
        rel = f.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(f, out)
        copied.append(out)
    return copied


def manifest(files: Iterable[Path], base: Path) -> dict:
    items = []
    for f in sorted(Path(x) for x in files):
        items.append({"path": f.relative_to(base).as_posix(),
                      "sha256": sha256_file(f),
                      "size": f.stat().st_size})
    return {"created": pd.Timestamp.now(tz="UTC").isoformat(),
            "tree_sha256": sha256_json(items),
            "files": items}


def env_lock() -> dict:
    import importlib.metadata as md
    pkgs = {}
    for dist in md.distributions():
        try:
            pkgs[dist.metadata["Name"]] = dist.version
        except Exception:                                   # pragma: no cover
            continue
    return {"python": sys.version.split()[0], "packages": dict(sorted(pkgs.items())),
            "platform": sys.platform}
