"""Positional Fortran HRO parser for OMNI_1min data (BSN timeframe)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from .config import OMNI_HRO_COLUMNS, OMNI_LINE_WIDTH, date_to_episode_id


def parse_omni_hro_file(
    path: Path,
    *,
    date_to_episode_fn: Callable[[str], str | None] | None = date_to_episode_id,
) -> pd.DataFrame:
    """Parse fixed-width 299-char OMNI HRO ASCII lines with strictly per-column fill masking."""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    while lines and not lines[-1].strip():
        lines.pop()
    if not lines:
        raise ValueError(f"Empty OMNI file: {path}")

    col_names = [col[0] for col in OMNI_HRO_COLUMNS]
    slices: list[tuple[int, int]] = []
    pos = 0
    for _, width, _, _ in OMNI_HRO_COLUMNS:
        slices.append((pos, pos + width))
        pos += width

    raw_columns: dict[str, list[str]] = {name: [] for name in col_names}
    for line_no, line in enumerate(lines, start=1):
        if len(line) != OMNI_LINE_WIDTH:
            raise ValueError(
                f"OMNI line {line_no} in {path.name} has length {len(line)}, "
                f"expected {OMNI_LINE_WIDTH}"
            )
        for name, (start, end) in zip(col_names, slices, strict=True):
            raw_columns[name].append(line[start:end])

    data: dict[str, np.ndarray] = {}
    for name, _, kind, fill_val in OMNI_HRO_COLUMNS:
        if kind == "int" and fill_val is None:
            arr_i = np.array([int(tok) for tok in raw_columns[name]], dtype=np.int64)
            data[name] = arr_i
        elif kind == "int":
            vals = np.array([int(tok) for tok in raw_columns[name]], dtype=np.float64)
            vals[vals == float(fill_val)] = np.nan
            data[name] = vals
        else:
            vals = np.array([float(tok) for tok in raw_columns[name]], dtype=np.float64)
            if fill_val is not None:
                vals[np.isclose(vals, float(fill_val), rtol=0.0, atol=1e-6)] = np.nan
            data[name] = vals

    df = pd.DataFrame(data)
    base_days = pd.to_datetime(
        df["year"] * 1000 + df["doy"], format="%Y%j", utc=True
    )
    timestamps = (
        base_days
        + pd.to_timedelta(df["hour"], unit="h")
        + pd.to_timedelta(df["minute"], unit="m")
    )
    df.insert(0, "timestamp_utc", timestamps)
    if date_to_episode_fn is None:
        episode_ids = pd.Series(pd.NA, index=df.index, dtype="string")
    else:
        episode_ids = timestamps.dt.strftime("%Y-%m-%d").map(date_to_episode_fn).astype("string")
    df.insert(1, "episode_id", episode_ids)
    df.insert(2, "time_frame", pd.Series("BSN", index=df.index, dtype="string"))
    return df


def parse_omni_any(
    path: Path,
    *,
    date_to_episode_fn: Callable[[str], str | None] | None = None,
) -> pd.DataFrame:
    """Parse OMNI 1-min data from HRO ASCII (.asc/.txt/.dat), Parquet (.parquet), or CSV (.csv)."""
    ext = path.suffix.lower()
    if ext in (".asc", ".txt", ".dat"):
        return parse_omni_hro_file(path, date_to_episode_fn=date_to_episode_fn)
    if ext == ".parquet":
        df = pd.read_parquet(path)
    elif ext == ".csv":
        df = pd.read_csv(path)
    else:
        raise ValueError(f"Unsupported OMNI file extension {path.suffix!r} for {path.name}")

    df = df.copy()
    if "timestamp_utc" not in df.columns:
        for alias in ("time_utc", "Timestamp", "datetime_utc"):
            if alias in df.columns:
                df = df.rename(columns={alias: "timestamp_utc"})
                break
    if "timestamp_utc" not in df.columns:
        raise ValueError(f"Missing timestamp_utc column in OMNI file {path.name}")

    df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
    df = df.sort_values("timestamp_utc").drop_duplicates(subset=["timestamp_utc"], keep="first")
    df = df.reset_index(drop=True)

    if "time_frame" not in df.columns:
        df["time_frame"] = pd.Series("BSN", index=df.index, dtype="string")
    else:
        df["time_frame"] = df["time_frame"].astype("string")

    if date_to_episode_fn is not None:
        df["episode_id"] = (
            df["timestamp_utc"].dt.strftime("%Y-%m-%d").map(date_to_episode_fn).astype("string")
        )
    elif "episode_id" not in df.columns:
        df["episode_id"] = pd.Series(pd.NA, index=df.index, dtype="string")
    else:
        df["episode_id"] = df["episode_id"].astype("string")
    return df


def process_omni(
    raw_root: Path,
    out_dir: Path,
) -> tuple[pd.DataFrame, dict[str, dict[str, object]], dict[str, object]]:
    """Parse OMNI_1min data and write omni_bsn_1min.parquet."""
    omni_dir = raw_root / "Solar Wind Data" / "SolarWind_Oct2026" / "OMNI_1min"
    asc_path = omni_dir / "omni_min_selected_days_Oct2026.asc"
    if not asc_path.exists():
        raise FileNotFoundError(f"Missing OMNI ASCII file: {asc_path}")

    df = parse_omni_hro_file(asc_path)
    sw_dir = out_dir / "solar_wind"
    sw_dir.mkdir(parents=True, exist_ok=True)
    df.to_parquet(sw_dir / "omni_bsn_1min.parquet", index=False, compression="zstd")

    available_dates = sorted(df["timestamp_utc"].dt.strftime("%Y-%m-%d").unique().tolist())
    rel = asc_path.relative_to(raw_root).as_posix()
    file_stats = {
        rel: {
            "row_count": int(len(df)),
            "valid_pct": round(100.0 * float(df["bz_gsm_nT"].notna().mean()), 4),
        }
    }
    summary = {
        "rows": int(len(df)),
        "time_frame": "BSN",
        "available_dates": available_dates,
        "sym_h_valid_count": int(df["sym_h_nT"].notna().sum()),
        "ae_valid_count": int(df["ae_nT"].notna().sum()),
        "bz_gsm_valid_count": int(df["bz_gsm_nT"].notna().sum()),
    }
    return df, file_stats, summary
