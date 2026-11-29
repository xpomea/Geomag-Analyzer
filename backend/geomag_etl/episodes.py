"""Dynamic storm episode date grouping and UTC auxiliary alignment utilities."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta

import numpy as np
import pandas as pd

from .config import EpisodeSpec, SWIPS_DEFAULT_ALLOWED_FLAGS
from .oulu import normalize_oulu_for_episode
from .solar_wind import (
    _MAG_VALUE_COLS,
    _SWIPS_VALUE_COLS,
    bin_swips_to_minute_grid,
)

__all__ = [
    "align_auxiliary_by_utc",
    "align_omni_to_episode",
    "align_oulu_to_episode",
    "align_solar1_to_episode",
    "group_dates_into_episode_specs",
]

_OMNI_ALIGN_VALUE_COLS = (
    "imf_spacecraft_id",
    "sw_spacecraft_id",
    "n_imf_points",
    "n_plasma_points",
    "percent_interp",
    "timeshift_sec",
    "rms_timeshift_sec",
    "rms_pfn",
    "dbot1_sec",
    "b_mag_nT",
    "bx_gse_nT",
    "by_gse_nT",
    "bz_gse_nT",
    "by_gsm_nT",
    "bz_gsm_nT",
    "rms_b_scalar_nT",
    "rms_b_vector_nT",
    "flow_speed_kms",
    "vx_gse_kms",
    "vy_gse_kms",
    "vz_gse_kms",
    "proton_n_cm3",
    "proton_T_K",
    "pdyn_nPa",
    "electric_field_mVm",
    "plasma_beta",
    "alfven_mach",
    "sc_x_gse_re",
    "sc_y_gse_re",
    "sc_z_gse_re",
    "bsn_x_gse_re",
    "bsn_y_gse_re",
    "bsn_z_gse_re",
    "ae_nT",
    "al_nT",
    "au_nT",
    "sym_d_nT",
    "sym_h_nT",
    "asy_d_nT",
    "asy_h_nT",
    "pc_n_index",
    "magnetosonic_mach",
)


def _coerce_iso_date(val: str | date) -> date:
    if isinstance(val, date):
        return val
    s = str(val).strip()
    if len(s) == 8 and s.isdigit():
        return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    return date.fromisoformat(s)


def _make_episode_id(dates_sorted: Sequence[date]) -> str:
    start = dates_sorted[0]
    end = dates_sorted[-1]
    if start == end:
        return f"storm_{start:%Y%m%d}"
    if start.year == end.year and start.month == end.month:
        return f"storm_{start:%Y%m%d}_{end:%d}"
    return f"storm_{start:%Y%m%d}_{end:%Y%m%d}"


def _make_episode_label(dates_sorted: Sequence[date]) -> str:
    start = dates_sorted[0]
    end = dates_sorted[-1]
    if start == end:
        return start.isoformat()
    return f"{start.isoformat()} .. {end.isoformat()}"


def group_dates_into_episode_specs(
    dates: Sequence[str | date],
    *,
    max_gap_days: int = 0,
    episode_id_override: str | None = None,
    label_override: str | None = None,
    omni_available: bool = False,
) -> list[EpisodeSpec]:
    """Group calendar dates into contiguous EpisodeSpec objects (or one explicit span)."""
    if not dates:
        raise ValueError("dates cannot be empty")
    if max_gap_days < 0:
        raise ValueError(f"max_gap_days must be >= 0, got {max_gap_days}")

    unique_dates = sorted({_coerce_iso_date(d) for d in dates})

    if episode_id_override is not None:
        start_d, end_d = unique_dates[0], unique_dates[-1]
        n_days = (end_d - start_d).days + 1
        span_dates = tuple((start_d + timedelta(days=i)).isoformat() for i in range(n_days))
        label = label_override if label_override is not None else _make_episode_label([start_d, end_d])
        return [
            EpisodeSpec(
                episode_id=episode_id_override,
                label=label,
                dates=span_dates,
                start_utc=f"{start_d.isoformat()}T00:00:00Z",
                end_utc=f"{end_d.isoformat()}T23:59:00Z",
                n_minutes=n_days * 1440,
                n_days=n_days,
                omni_available=bool(omni_available),
            )
        ]

    groups: list[list[date]] = [[unique_dates[0]]]
    for d in unique_dates[1:]:
        if (d - groups[-1][-1]).days <= max_gap_days + 1:
            groups[-1].append(d)
        else:
            groups.append([d])

    specs: list[EpisodeSpec] = []
    for grp in groups:
        start_d, end_d = grp[0], grp[-1]
        n_days = (end_d - start_d).days + 1
        span_dates = tuple((start_d + timedelta(days=i)).isoformat() for i in range(n_days))
        specs.append(
            EpisodeSpec(
                episode_id=_make_episode_id(grp),
                label=label_override if label_override is not None and len(groups) == 1 else _make_episode_label(grp),
                dates=span_dates,
                start_utc=f"{start_d.isoformat()}T00:00:00Z",
                end_utc=f"{end_d.isoformat()}T23:59:00Z",
                n_minutes=n_days * 1440,
                n_days=n_days,
                omni_available=bool(omni_available),
            )
        )
    return specs


def align_auxiliary_by_utc(
    df: pd.DataFrame,
    ep_timestamps: pd.DatetimeIndex,
    *,
    episode_id: str,
    time_frame: str | None = None,
    timestamp_col: str = "timestamp_utc",
) -> pd.DataFrame:
    """Left-align any timestamped auxiliary DataFrame onto an episode 1-min UTC grid."""
    target_idx = pd.DatetimeIndex(ep_timestamps).tz_convert("UTC")
    grid = pd.DataFrame({"timestamp_utc": target_idx})
    if df.empty:
        merged = grid
    else:
        work = df.copy()
        if timestamp_col != "timestamp_utc":
            work = work.rename(columns={timestamp_col: "timestamp_utc"})
        work["timestamp_utc"] = pd.to_datetime(work["timestamp_utc"], utc=True)
        work = work.sort_values("timestamp_utc").drop_duplicates(
            subset=["timestamp_utc"], keep="first"
        )
        drop_cols = [c for c in ("episode_id", "time_frame") if c in work.columns]
        merged = grid.merge(work.drop(columns=drop_cols), on="timestamp_utc", how="left")

    merged.insert(1, "episode_id", pd.Series(episode_id, index=merged.index, dtype="string"))
    if time_frame is not None:
        merged.insert(2, "time_frame", pd.Series(time_frame, index=merged.index, dtype="string"))
    return merged


def align_omni_to_episode(
    omni_df: pd.DataFrame,
    ep_timestamps: pd.DatetimeIndex,
    *,
    episode_id: str,
) -> tuple[pd.DataFrame, bool]:
    """Align OMNI data onto episode UTC timestamps and report whether any valid data overlaps."""
    aligned = align_auxiliary_by_utc(
        omni_df,
        ep_timestamps,
        episode_id=episode_id,
        time_frame="BSN",
    )
    if "year" not in aligned.columns:
        aligned["year"] = aligned["timestamp_utc"].dt.year.astype(np.int64)
    if "doy" not in aligned.columns:
        aligned["doy"] = aligned["timestamp_utc"].dt.day_of_year.astype(np.int64)
    if "hour" not in aligned.columns:
        aligned["hour"] = aligned["timestamp_utc"].dt.hour.astype(np.int64)
    if "minute" not in aligned.columns:
        aligned["minute"] = aligned["timestamp_utc"].dt.minute.astype(np.int64)

    for col in _OMNI_ALIGN_VALUE_COLS:
        if col not in aligned.columns:
            aligned[col] = np.nan
        else:
            aligned[col] = pd.to_numeric(aligned[col], errors="coerce").astype(np.float64)

    check_cols = [
        c
        for c in ("bz_gsm_nT", "b_mag_nT", "flow_speed_kms", "vx_gse_kms", "sym_h_nT", "ae_nT")
        if c in aligned.columns
    ]
    has_data = bool(aligned[check_cols].notna().any().any()) if check_cols else False
    return aligned, has_data


def align_oulu_to_episode(
    oulu_df: pd.DataFrame,
    ep_timestamps: pd.DatetimeIndex,
    *,
    episode_id: str,
    quiet_window_minutes: int = 360,
) -> tuple[pd.DataFrame, float | None, bool]:
    """Align OULU NM data onto episode UTC timestamps and compute quiet baseline."""
    aligned, baseline_cpm = normalize_oulu_for_episode(
        oulu_df,
        ep_timestamps,
        episode_id=episode_id,
        quiet_window_minutes=quiet_window_minutes,
    )
    has_data = bool(
        aligned[["corrected_cpm", "delta_n_pct"]].notna().any().any()
    )
    return aligned, baseline_cpm, has_data


def align_solar1_to_episode(
    ep_timestamps: pd.DatetimeIndex,
    *,
    episode_id: str,
    mag_df: pd.DataFrame | None = None,
    swips_df: pd.DataFrame | None = None,
    allowed_flags: Sequence[int] = SWIPS_DEFAULT_ALLOWED_FLAGS,
    apply_physical_limits: bool = True,
) -> tuple[pd.DataFrame, bool]:
    """Align optional SOLAR-1 MAG and SWiPS dataframes onto an episode UTC grid."""
    target_idx = pd.DatetimeIndex(ep_timestamps).tz_convert("UTC")
    n_target = len(target_idx)

    if mag_df is not None and not mag_df.empty:
        mag_aligned = align_auxiliary_by_utc(
            mag_df,
            target_idx,
            episode_id=episode_id,
            time_frame="L1",
        )
        for col in _MAG_VALUE_COLS:
            if col not in mag_aligned.columns:
                mag_aligned[col] = np.nan
        mag_aligned["b_mag_gsm_nT"] = np.sqrt(
            mag_aligned["bx_gsm_nT"] ** 2
            + mag_aligned["by_gsm_nT"] ** 2
            + mag_aligned["bz_gsm_nT"] ** 2
        )
    else:
        mag_aligned = pd.DataFrame(
            {
                "timestamp_utc": target_idx,
                "episode_id": pd.Series(episode_id, index=range(n_target), dtype="string"),
                "time_frame": pd.Series("L1", index=range(n_target), dtype="string"),
                **{col: np.full(n_target, np.nan, dtype=np.float64) for col in _MAG_VALUE_COLS},
                "b_mag_gsm_nT": np.full(n_target, np.nan, dtype=np.float64),
            }
        )

    if swips_df is not None and not swips_df.empty:
        swips_binned = bin_swips_to_minute_grid(
            swips_df,
            target_idx,
            allowed_flags=allowed_flags,
            apply_physical_limits=apply_physical_limits,
        )
    else:
        swips_binned = pd.DataFrame(
            {
                "timestamp_utc": target_idx,
                **{col: np.full(n_target, np.nan, dtype=np.float64) for col in _SWIPS_VALUE_COLS},
                "swips_flags": pd.Series(pd.NA, index=range(n_target), dtype="Int16"),
                "sweep_offset_sec": np.full(n_target, np.nan, dtype=np.float64),
                "is_swips_valid": np.zeros(n_target, dtype=bool),
            }
        )

    out_df = pd.concat(
        [
            mag_aligned[
                [
                    "timestamp_utc",
                    "episode_id",
                    "time_frame",
                    "bx_gse_nT",
                    "by_gse_nT",
                    "bz_gse_nT",
                    "bx_gsm_nT",
                    "by_gsm_nT",
                    "bz_gsm_nT",
                    "b_mag_gsm_nT",
                ]
            ].reset_index(drop=True),
            swips_binned.drop(columns=["timestamp_utc"]).reset_index(drop=True),
        ],
        axis=1,
    )
    out_df["episode_id"] = out_df["episode_id"].astype("string")
    out_df["time_frame"] = out_df["time_frame"].astype("string")

    has_mag = bool(out_df[["bz_gsm_nT", "bx_gsm_nT", "by_gsm_nT"]].notna().any().any())
    has_swips = bool(out_df["is_swips_valid"].any())
    return out_df, (has_mag or has_swips)
