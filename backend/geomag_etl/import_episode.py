"""CLI and library importer for custom storm episodes into data/custom_episodes/."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from geomag_core.qc import QCReport, run_network_qc

from .config import (
    BASELINE_NORM_THRESHOLD_NT,
    DEFAULT_CUSTOM_EPISODES_DIR,
    EPISODES,
    OULU_STATION_META,
)
from .episodes import (
    align_omni_to_episode,
    align_oulu_to_episode,
    align_solar1_to_episode,
    group_dates_into_episode_specs,
)
from .intermagnet import (
    IagaDayRecord,
    _canonical_coords,
    align_day_record_to_episode,
    deduplicate_iaga_records,
    infer_station_region,
    max_invalid_run,
    parse_iaga2002_file,
)
from .omni import parse_omni_any
from .oulu import parse_oulu_csv
from .solar_wind import parse_solar1_mag_csvs, parse_solar1_swips_csvs

EPISODE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")

_CONTENT_HASH_FILES = (
    "geomag.parquet",
    "omni_bsn_1min.parquet",
    "oulu_nm_1min.parquet",
    "qc_report.json",
    "solar1_l1_1min.parquet",
)

__all__ = [
    "EPISODE_ID_RE",
    "CustomEpisodeImportResult",
    "EpisodeConflictError",
    "EpisodeExistsError",
    "import_custom_episode",
    "main",
    "validate_episode_id",
]


class EpisodeConflictError(ValueError):
    """Raised when a custom episode ID conflicts with a built-in or existing episode."""


class EpisodeExistsError(EpisodeConflictError):
    """Raised when a custom episode directory already exists and overwrite=False."""


@dataclass(frozen=True)
class CustomEpisodeImportResult:
    """Summary returned after atomically writing a custom episode bundle."""

    episode_id: str
    episode_dir: Path
    manifest: dict[str, Any]
    qc_summary: dict[str, Any]
    files_parsed: int
    duplicates_resolved: int
    stations_count: int
    warnings: tuple[str, ...]


def validate_episode_id(episode_id: str) -> str:
    """Validate safe lowercase episode_id matching ^[a-z0-9][a-z0-9_-]{1,63}$."""
    if not isinstance(episode_id, str) or not EPISODE_ID_RE.match(episode_id):
        raise ValueError(
            f"Invalid episode_id {episode_id!r}; expected lowercase slug matching "
            f"{EPISODE_ID_RE.pattern!r}."
        )
    return episode_id


def _coerce_date_bound(value: str | date | None) -> date | None:
    if value is None:
        return None
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if len(text) == 8 and text.isdigit():
        return date(int(text[:4]), int(text[4:6]), int(text[6:8]))
    return date.fromisoformat(text)


def _expand_min_paths(min_paths: Path | str | Iterable[Path | str]) -> list[Path]:
    raw_items = [min_paths] if isinstance(min_paths, (Path, str)) else list(min_paths)
    found: list[Path] = []
    seen: set[Path] = set()
    for item in raw_items:
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"INTERMAGNET input path does not exist: {p}")
        candidates = sorted(p.rglob("*.min")) if p.is_dir() else [p]
        for cand in candidates:
            if cand.is_file():
                resolved = cand.resolve()
                if resolved not in seen:
                    seen.add(resolved)
                    found.append(cand)
    if not found:
        raise ValueError("No .min files found in the provided min_paths.")
    return sorted(found, key=lambda path: str(path))


def _normalize_aux_paths(paths: Path | str | Iterable[Path | str] | None) -> list[Path]:
    if not paths:
        return []
    raw_items = [paths] if isinstance(paths, (Path, str)) else list(paths)
    resolved: list[Path] = []
    for item in raw_items:
        p = Path(item)
        if not p.exists():
            raise FileNotFoundError(f"Auxiliary input file does not exist: {p}")
        if p.is_dir():
            resolved.extend(sorted(f for f in p.iterdir() if f.is_file()))
        else:
            resolved.append(p)
    return resolved


def _json_safe_float(value: Any) -> float | None:
    if value is None:
        return None
    f_val = float(value)
    return f_val if math.isfinite(f_val) else None


def _compute_bundle_content_sha256(bundle_dir: Path) -> str:
    digest = hashlib.sha256()
    for fname in _CONTENT_HASH_FILES:
        fpath = bundle_dir / fname
        if not fpath.is_file():
            continue
        size = fpath.stat().st_size
        digest.update(f"{fname}\0{size}\0".encode("utf-8"))
        with fpath.open("rb") as fh:
            while True:
                chunk = fh.read(65_536)
                if not chunk:
                    break
                digest.update(chunk)
    return digest.hexdigest()


def _swap_dir_atomic(tmp_dir: Path, target_dir: Path, *, overwrite: bool) -> None:
    if not target_dir.exists():
        os.replace(tmp_dir, target_dir)
        return
    if not overwrite:
        raise EpisodeExistsError(
            f"Custom episode directory already exists: {target_dir}. "
            "Pass overwrite=True to replace it."
        )
    backup_dir = target_dir.parent / f".bak_{target_dir.name}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    os.replace(target_dir, backup_dir)
    try:
        os.replace(tmp_dir, target_dir)
    except Exception:
        if backup_dir.exists() and not target_dir.exists():
            os.replace(backup_dir, target_dir)
        raise
    else:
        shutil.rmtree(backup_dir, ignore_errors=True)


def import_custom_episode(
    episode_id: str,
    label: str,
    min_paths: Path | str | Sequence[Path | str],
    *,
    omni_paths: Path | str | Sequence[Path | str] = (),
    oulu_paths: Path | str | Sequence[Path | str] = (),
    solar1_mag_paths: Path | str | Sequence[Path | str] = (),
    solar1_swips_paths: Path | str | Sequence[Path | str] = (),
    out_root: Path = DEFAULT_CUSTOM_EPISODES_DIR,
    start_date: str | date | None = None,
    end_date: str | date | None = None,
    enable_despike: bool = True,
    run_full_qc: bool = True,
    max_days: int | None = 31,
    overwrite: bool = False,
    known_station_regions: Mapping[str, str] | None = None,
    builtin_episode_ids: Iterable[str] | None = None,
    variation_step_policy: str = "flag_qc_exclude",
) -> CustomEpisodeImportResult:
    """Parse local INTERMAGNET + optional aux files, run unified QC, and write atomically."""
    validate_episode_id(episode_id)
    reserved_ids = {ep.episode_id for ep in EPISODES}
    if builtin_episode_ids is not None:
        reserved_ids |= {str(eid) for eid in builtin_episode_ids}
    if episode_id in reserved_ids:
        raise EpisodeConflictError(
            f"Episode ID {episode_id!r} collides with a built-in reference episode."
        )

    out_root = Path(out_root)
    target_dir = out_root / episode_id
    if target_dir.exists() and not overwrite:
        raise EpisodeExistsError(
            f"Custom episode {episode_id!r} already exists at {target_dir} (overwrite=False)."
        )

    start_d = _coerce_date_bound(start_date)
    end_d = _coerce_date_bound(end_date)
    if start_d is not None and end_d is not None and start_d > end_d:
        raise ValueError(f"start_date ({start_d}) must be <= end_date ({end_d}).")

    expanded_min = _expand_min_paths(min_paths)
    parsed_pairs: list[tuple[Path, IagaDayRecord]] = []
    for path in expanded_min:
        rec = parse_iaga2002_file(path)
        file_d = rec.timestamps_utc[0].date()
        if start_d is not None and file_d < start_d:
            continue
        if end_d is not None and file_d > end_d:
            continue
        parsed_pairs.append((path, rec))

    if not parsed_pairs:
        raise ValueError(
            "No INTERMAGNET records remain after applying the requested date range filter."
        )

    selected_map, dedup_resolved = deduplicate_iaga_records(parsed_pairs)
    record_dates = sorted({file_date for _, file_date in selected_map.keys()})
    ep_spec = group_dates_into_episode_specs(
        record_dates,
        episode_id_override=episode_id,
        label_override=label.strip() or episode_id,
    )[0]

    if max_days is not None and max_days > 0 and ep_spec.n_days > max_days:
        raise ValueError(
            f"Episode {episode_id!r} spans {ep_spec.n_days} days, exceeding max_days={max_days}."
        )

    ep_timestamps = pd.date_range(ep_spec.start_utc, ep_spec.end_utc, freq="1min", tz="UTC")
    n_ep = len(ep_timestamps)

    station_coord_history: dict[str, list[tuple[str, float, float]]] = {}
    station_meta_raw: dict[str, dict[str, Any]] = {}
    station_valid_chunks: dict[str, list[np.ndarray]] = {}
    selected_by_station_date: dict[tuple[str, str], IagaDayRecord] = {}

    for path, rec in sorted(selected_map.values(), key=lambda pair: str(pair[0])):
        file_date = rec.timestamps_utc[0].strftime("%Y-%m-%d")
        selected_by_station_date[(rec.iaga_code, file_date)] = rec
        station_coord_history.setdefault(rec.iaga_code, []).append(
            (file_date, rec.lat_deg, rec.lon_deg)
        )
        station_meta_raw.setdefault(
            rec.iaga_code,
            {
                "iaga_code": rec.iaga_code,
                "station_name": rec.station_name,
                "station_type": "magnetometer",
                "parent_hint": path.parent.parent.name if path.parent.parent != path.parent else "",
                "elev_m": rec.elev_m,
                "orig_format": rec.orig_format,
                "source_of_data": rec.source_of_data,
            },
        )
        if bool(np.any(rec.is_valid_xyz)):
            station_valid_chunks.setdefault(rec.iaga_code, []).append(
                np.column_stack(
                    [
                        rec.x_nT[rec.is_valid_xyz],
                        rec.y_nT[rec.is_valid_xyz],
                        rec.z_nT[rec.is_valid_xyz],
                    ]
                )
            )

    station_coords_canon: dict[str, tuple[float, float]] = {}
    stations_manifest: list[dict[str, Any]] = []
    for iaga in sorted(station_meta_raw.keys()):
        canon_lat, canon_lon = _canonical_coords(station_coord_history[iaga])
        station_coords_canon[iaga] = (canon_lat, canon_lon)
        chunks = station_valid_chunks.get(iaga, [])
        if chunks:
            all_xyz = np.vstack(chunks)
            mean_norm = float(np.linalg.norm(all_xyz.mean(axis=0)))
        else:
            mean_norm = 0.0
        has_baseline = bool(mean_norm >= BASELINE_NORM_THRESHOLD_NT)
        meta = station_meta_raw[iaga]
        region = infer_station_region(
            canon_lat,
            canon_lon,
            iaga_code=iaga,
            parent_hint=str(meta["parent_hint"]),
            known_station_regions=known_station_regions,
        )
        stations_manifest.append(
            {
                "iaga_code": iaga,
                "station_name": str(meta["station_name"]),
                "station_type": "magnetometer",
                "region": region,
                "lat_deg": float(canon_lat),
                "lon_deg": float(canon_lon),
                "elev_m": float(meta["elev_m"]),
                "orig_format": str(meta["orig_format"]),
                "has_baseline": has_baseline,
                "mean_vec_norm_nT": round(mean_norm, 3),
                "days_present": len(station_coord_history[iaga]),
                "source_of_data": str(meta["source_of_data"]),
                "cutoff_rigidity_gv": None,
                "barometric_coeff": None,
            }
        )

    raw_ep_xyz: dict[str, np.ndarray] = {}
    raw_ep_f: dict[str, np.ndarray | None] = {}
    raw_ep_valid: dict[str, np.ndarray] = {}
    day_records_ep: dict[str, list[tuple[int, str, IagaDayRecord]]] = {}

    for iaga in sorted(station_meta_raw.keys()):
        xyz = np.full((n_ep, 3), np.nan, dtype=np.float64)
        f_arr = np.full(n_ep, np.nan, dtype=np.float64)
        valid = np.zeros(n_ep, dtype=bool)
        day_recs: list[tuple[int, str, IagaDayRecord]] = []

        for day_idx, date_str in enumerate(ep_spec.dates):
            rec = selected_by_station_date.get((iaga, date_str))
            if rec is None:
                continue
            pos = align_day_record_to_episode(ep_timestamps, rec, episode_id=episode_id)
            xyz[pos, 0] = rec.x_nT
            xyz[pos, 1] = rec.y_nT
            xyz[pos, 2] = rec.z_nT
            f_arr[pos] = rec.f_scalar_nT
            valid[pos] = rec.is_valid_xyz
            day_recs.append((day_idx, date_str, rec))

        raw_ep_xyz[iaga] = xyz
        raw_ep_f[iaga] = f_arr
        raw_ep_valid[iaga] = valid
        day_records_ep[iaga] = day_recs

    ts_unix_s = ep_timestamps.as_unit("ns").astype("int64").to_numpy(dtype=np.float64) / 1e9
    qc_report: QCReport = run_network_qc(
        raw_ep_xyz,
        station_coords_canon,
        station_f=raw_ep_f,
        station_valid=raw_ep_valid,
        timestamps_unix_s=ts_unix_s,
        enable_despike=enable_despike,
        max_interp_gap=3,
        detect_flatlines_enabled=run_full_qc,
        detect_plateaus_enabled=run_full_qc,
        detect_steps_enabled=run_full_qc,
        variation_step_policy=variation_step_policy,
    )

    ep_frames: list[pd.DataFrame] = []
    availability_manifest: list[dict[str, Any]] = []
    for iaga in sorted(raw_ep_xyz.keys()):
        cleaned = qc_report.cleaned_xyz[iaga]
        valid = qc_report.is_valid_xyz[iaga]
        is_interp = qc_report.is_interpolated[iaga]
        was_despiked = qc_report.was_despiked[iaga]
        is_qc_clean = qc_report.is_qc_clean[iaga]
        f_raw = raw_ep_f[iaga]
        assert f_raw is not None

        ep_frames.append(
            pd.DataFrame(
                {
                    "timestamp_utc": ep_timestamps,
                    "station_iaga": iaga,
                    "x_nT": cleaned[:, 0],
                    "y_nT": cleaned[:, 1],
                    "z_nT": cleaned[:, 2],
                    "f_scalar_nT": f_raw,
                    "is_valid_xyz": valid,
                    "is_interpolated": is_interp,
                    "was_despiked": was_despiked,
                    "is_qc_clean": is_qc_clean,
                }
            )
        )

        for day_idx, date_str, rec in day_records_ep[iaga]:
            sl = slice(day_idx * 1440, (day_idx + 1) * 1440)
            day_valid = valid[sl]
            day_f = f_raw[sl]
            valid_cnt = int(np.sum(day_valid))
            availability_manifest.append(
                {
                    "station_iaga": iaga,
                    "file_date": date_str,
                    "episode_id": episode_id,
                    "quality_code": rec.quality_code,
                    "orig_format": rec.orig_format,
                    "valid_vector_count": valid_cnt,
                    "valid_vector_pct": round(100.0 * valid_cnt / 1440.0, 4),
                    "f_missing_count": int(np.sum(~np.isfinite(day_f))),
                    "f_only_missing_count": int(np.sum((~np.isfinite(day_f)) & day_valid)),
                    "interpolated_count": int(np.sum(is_interp[sl])),
                    "max_gap_min": max_invalid_run(day_valid),
                    "despiked_count": int(np.sum(was_despiked[sl])),
                    "file_lat_deg": float(rec.lat_deg),
                    "file_lon_deg": float(rec.lon_deg),
                }
            )

    geomag_df = pd.concat(ep_frames, ignore_index=True)
    geomag_df["station_iaga"] = geomag_df["station_iaga"].astype("string")

    warnings_list: list[str] = []
    if dedup_resolved:
        warnings_list.append(
            f"Resolved {len(dedup_resolved)} duplicate (station, date) INTERMAGNET file(s) "
            "using d > q > p > v priority."
        )

    # Optional auxiliary sources aligned onto episode UTC grid.
    omni_files = _normalize_aux_paths(omni_paths)
    omni_df_out: pd.DataFrame | None = None
    omni_available = False
    if omni_files:
        omni_parts = [parse_omni_any(p, date_to_episode_fn=None) for p in omni_files]
        omni_raw = pd.concat(omni_parts, ignore_index=True)
        omni_aligned, has_omni = align_omni_to_episode(
            omni_raw, ep_timestamps, episode_id=episode_id
        )
        if has_omni:
            omni_df_out = omni_aligned
            omni_available = True
        else:
            warnings_list.append(
                "Provided OMNI file(s) had no overlapping valid samples for this episode."
            )

    oulu_files = _normalize_aux_paths(oulu_paths)
    oulu_df_out: pd.DataFrame | None = None
    oulu_available = False
    oulu_baseline_cpm: float | None = None
    if oulu_files:
        oulu_parts = [parse_oulu_csv(p) for p in oulu_files]
        oulu_raw = pd.concat(oulu_parts, ignore_index=True)
        oulu_aligned, baseline_cpm, has_oulu = align_oulu_to_episode(
            oulu_raw, ep_timestamps, episode_id=episode_id
        )
        if has_oulu:
            oulu_df_out = oulu_aligned
            oulu_available = True
            oulu_baseline_cpm = baseline_cpm
            stations_manifest.append(
                {
                    "iaga_code": str(OULU_STATION_META["iaga_code"]),
                    "station_name": str(OULU_STATION_META["station_name"]),
                    "station_type": str(OULU_STATION_META["station_type"]),
                    "region": str(OULU_STATION_META["region"]),
                    "lat_deg": float(OULU_STATION_META["lat_deg"]),
                    "lon_deg": float(OULU_STATION_META["lon_deg"]),
                    "elev_m": float(OULU_STATION_META["elev_m"]),
                    "orig_format": str(OULU_STATION_META["orig_format"]),
                    "has_baseline": bool(OULU_STATION_META["has_baseline"]),
                    "mean_vec_norm_nT": _json_safe_float(OULU_STATION_META["mean_vec_norm_nT"]),
                    "days_present": int(ep_spec.n_days),
                    "source_of_data": str(OULU_STATION_META["source_of_data"]),
                    "cutoff_rigidity_gv": _json_safe_float(
                        OULU_STATION_META["cutoff_rigidity_gv"]
                    ),
                    "barometric_coeff": _json_safe_float(OULU_STATION_META["barometric_coeff"]),
                }
            )
        else:
            warnings_list.append(
                "Provided OULU NM CSV file(s) had no overlapping valid samples for this episode."
            )

    s1_mag_files = _normalize_aux_paths(solar1_mag_paths)
    s1_swips_files = _normalize_aux_paths(solar1_swips_paths)
    solar1_df_out: pd.DataFrame | None = None
    solar1_available = False
    if s1_mag_files or s1_swips_files:
        mag_df = (
            parse_solar1_mag_csvs(
                csv_paths=s1_mag_files,
                target_timestamps=ep_timestamps,
                episode_id=episode_id,
            )[0]
            if s1_mag_files
            else None
        )
        swips_df = (
            parse_solar1_swips_csvs(csv_paths=s1_swips_files)[0]
            if s1_swips_files
            else None
        )
        s1_aligned, has_s1 = align_solar1_to_episode(
            ep_timestamps,
            episode_id=episode_id,
            mag_df=mag_df,
            swips_df=swips_df,
        )
        if has_s1:
            solar1_df_out = s1_aligned
            solar1_available = True
        else:
            warnings_list.append(
                "Provided SOLAR-1 file(s) had no overlapping valid samples for this episode."
            )

    # Write staging temp directory and swap atomically into out_root / episode_id.
    out_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_root / f".tmp_{episode_id}_{os.getpid()}_{uuid.uuid4().hex[:8]}"
    tmp_dir.mkdir(parents=True, exist_ok=False)
    try:
        geomag_df.to_parquet(tmp_dir / "geomag.parquet", index=False, compression="zstd")
        if omni_df_out is not None:
            omni_df_out.to_parquet(
                tmp_dir / "omni_bsn_1min.parquet", index=False, compression="zstd"
            )
        if oulu_df_out is not None:
            oulu_df_out.to_parquet(
                tmp_dir / "oulu_nm_1min.parquet", index=False, compression="zstd"
            )
        if solar1_df_out is not None:
            solar1_df_out.to_parquet(
                tmp_dir / "solar1_l1_1min.parquet", index=False, compression="zstd"
            )

        timestamps_iso = [ts.isoformat().replace("+00:00", "Z") for ts in ep_timestamps]
        qc_report_payload = qc_report.to_report_dict(timestamps_iso=timestamps_iso)
        qc_report_payload["dedup_resolved"] = dedup_resolved
        (tmp_dir / "qc_report.json").write_text(
            json.dumps(qc_report_payload, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

        content_sha256 = _compute_bundle_content_sha256(tmp_dir)
        qc_summary = qc_report.to_summary_dict()
        manifest: dict[str, Any] = {
            "schema_version": "1.0",
            "episode_id": episode_id,
            "label": ep_spec.label,
            "start_utc": ep_spec.start_utc,
            "end_utc": ep_spec.end_utc,
            "n_minutes": int(ep_spec.n_minutes),
            "n_days": int(ep_spec.n_days),
            "source": "custom",
            "solar1_available": bool(solar1_available),
            "omni_available": bool(omni_available),
            "oulu_available": bool(oulu_available),
            "oulu_baseline_cpm": _json_safe_float(oulu_baseline_cpm),
            "content_sha256": content_sha256,
            "imported_utc": datetime.now(UTC).isoformat().replace("+00:00", "Z"),
            "dedup_resolved_count": len(dedup_resolved),
            "warnings": warnings_list,
            "qc_summary": qc_summary,
            "stations": stations_manifest,
            "availability": availability_manifest,
        }
        (tmp_dir / "episode_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False, allow_nan=False),
            encoding="utf-8",
        )

        _swap_dir_atomic(tmp_dir, target_dir, overwrite=overwrite)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return CustomEpisodeImportResult(
        episode_id=episode_id,
        episode_dir=target_dir,
        manifest=manifest,
        qc_summary=qc_summary,
        files_parsed=len(parsed_pairs),
        duplicates_resolved=len(dedup_resolved),
        stations_count=len(stations_manifest),
        warnings=tuple(warnings_list),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint: `python -m geomag_etl.import_episode`."""
    parser = argparse.ArgumentParser(
        description="Import local INTERMAGNET (.min) and optional OMNI/OULU/SOLAR-1 into data/custom_episodes/."
    )
    parser.add_argument("--episode-id", required=True, help="Slug ID matching ^[a-z0-9][a-z0-9_-]{1,63}$.")
    parser.add_argument("--label", required=True, help="Human-readable episode title.")
    parser.add_argument(
        "--min-dir",
        action="append",
        type=Path,
        default=[],
        help="Directory (scanned recursively) containing IAGA-2002 .min files. Repeatable.",
    )
    parser.add_argument(
        "--min-file",
        action="append",
        type=Path,
        default=[],
        help="Individual IAGA-2002 .min file path. Repeatable.",
    )
    parser.add_argument("--start-date", default=None, help="Optional inclusive YYYY-MM-DD lower filter.")
    parser.add_argument("--end-date", default=None, help="Optional inclusive YYYY-MM-DD upper filter.")
    parser.add_argument(
        "--omni",
        action="append",
        type=Path,
        default=[],
        help="Optional OMNI 1-min file (.asc, .parquet, .csv). Repeatable.",
    )
    parser.add_argument(
        "--oulu",
        action="append",
        type=Path,
        default=[],
        help="Optional OULU NM 1-min CSV file. Repeatable.",
    )
    parser.add_argument(
        "--solar1-mag",
        action="append",
        type=Path,
        default=[],
        help="Optional SOLAR-1 MAG 1-min CSV file. Repeatable.",
    )
    parser.add_argument(
        "--solar1-swips",
        action="append",
        type=Path,
        default=[],
        help="Optional SOLAR-1 SWiPS 1-min CSV file. Repeatable.",
    )
    parser.add_argument(
        "--out-root",
        type=Path,
        default=DEFAULT_CUSTOM_EPISODES_DIR,
        help="Destination root directory for custom episodes.",
    )
    parser.add_argument(
        "--max-days",
        type=int,
        default=31,
        help="Maximum allowed episode span in days (0 disables limit).",
    )
    parser.add_argument("--no-despike", action="store_true", help="Disable network despiking.")
    parser.add_argument(
        "--no-full-qc",
        action="store_true",
        help="Disable plateau/flatline/baseline-step detectors.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Atomically replace existing episode directory if present.",
    )

    args = parser.parse_args(argv)
    min_inputs = [*args.min_dir, *args.min_file]
    if not min_inputs:
        parser.error("At least one --min-dir or --min-file must be provided.")

    res = import_custom_episode(
        args.episode_id,
        args.label,
        min_inputs,
        omni_paths=args.omni,
        oulu_paths=args.oulu,
        solar1_mag_paths=args.solar1_mag,
        solar1_swips_paths=args.solar1_swips,
        out_root=args.out_root,
        start_date=args.start_date,
        end_date=args.end_date,
        enable_despike=not args.no_despike,
        run_full_qc=not args.no_full_qc,
        max_days=None if args.max_days <= 0 else args.max_days,
        overwrite=args.overwrite,
    )
    print(
        f"Imported {res.episode_id} -> {res.episode_dir} "
        f"({res.files_parsed} files, {res.stations_count} stations, "
        f"dedup={res.duplicates_resolved}, despiked={res.qc_summary['despiked_points']}, "
        f"plateaus={res.qc_summary['plateau_windows']}, flatlines={res.qc_summary['flatline_windows']}, "
        f"sha256={res.manifest['content_sha256'][:12]})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
