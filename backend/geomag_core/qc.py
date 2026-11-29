"""Unified geomagnetic network quality control (QC) layer.

Provides:
- Vectorized chunked cross-station 1st-difference MAD/Hampel despiking
- Multi-minute instrumental plateau detection (F-consistency + neighbor residual)
- 3-axis and 1-axis sensor flatline detection
- Daily night-MLT cross-station baseline step detection
- Deterministic ``run_network_qc`` facade and JSON-serializable ``QCReport``
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
import math
from typing import Any

import numpy as np

from .conventions import has_valid_baseline, haversine_km, interpolate_short_gaps
from .mlt import compute_mlt_array, geo_to_magnetic_dipole

QC_VERSION = "1.0.0"

__all__ = [
    "QC_VERSION",
    "BaselineStepEvent",
    "QCInterval",
    "QCReport",
    "despike_station_network",
    "despike_station_network_chunked",
    "detect_baseline_steps",
    "detect_flatlines",
    "detect_instrumental_plateaus",
    "run_network_qc",
]


@dataclass(frozen=True)
class QCInterval:
    """Detected anomalous time interval [start_idx, end_idx) for one station."""

    station_iaga: str
    start_idx: int
    end_idx: int
    reason: str
    max_metric_nT: float
    channel: str

    def to_dict(self, timestamps_iso: Sequence[str] | None = None) -> dict[str, Any]:
        """Serialize interval to a strictly finite JSON-compatible dictionary."""
        metric = float(self.max_metric_nT)
        if not math.isfinite(metric):
            metric = 0.0
        out: dict[str, Any] = {
            "station_iaga": self.station_iaga,
            "start_idx": int(self.start_idx),
            "end_idx": int(self.end_idx),
            "duration_min": int(max(0, self.end_idx - self.start_idx)),
            "reason": self.reason,
            "max_metric_nT": round(metric, 4),
            "channel": self.channel,
        }
        if timestamps_iso is not None and 0 <= self.start_idx < self.end_idx <= len(timestamps_iso):
            out["start_utc"] = str(timestamps_iso[self.start_idx])
            out["end_utc"] = str(timestamps_iso[self.end_idx - 1])
        return out


@dataclass(frozen=True)
class BaselineStepEvent:
    """Detected inter-day baseline offset step on one station component."""

    station_iaga: str
    component: str
    date_before: str
    date_after: str
    raw_step_nT: float
    neighbor_median_step_nT: float
    residual_step_nT: float
    n_neighbors_used: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize baseline step event to a strictly finite JSON-compatible dictionary."""
        return {
            "station_iaga": self.station_iaga,
            "component": self.component,
            "date_before": self.date_before,
            "date_after": self.date_after,
            "raw_step_nT": round(float(self.raw_step_nT), 4),
            "neighbor_median_step_nT": round(float(self.neighbor_median_step_nT), 4),
            "residual_step_nT": round(float(self.residual_step_nT), 4),
            "n_neighbors_used": int(self.n_neighbors_used),
        }


@dataclass
class QCReport:
    """Complete deterministic output of ``run_network_qc``."""

    qc_version: str
    cleaned_xyz: dict[str, np.ndarray]
    is_valid_xyz: dict[str, np.ndarray]
    is_interpolated: dict[str, np.ndarray]
    was_despiked: dict[str, np.ndarray]
    plateau_masks: dict[str, np.ndarray]
    flatline_masks: dict[str, np.ndarray]
    baseline_step_masks: dict[str, np.ndarray]
    is_qc_clean: dict[str, np.ndarray]
    plateau_intervals: list[QCInterval]
    flatline_intervals: list[QCInterval]
    baseline_step_events: list[BaselineStepEvent]
    variation_step_policy: str = "flag_qc_exclude"

    def to_summary_dict(self) -> dict[str, Any]:
        """Return compact JSON-serializable QC summary counts."""
        despiked_points = int(sum(int(np.sum(m)) for m in self.was_despiked.values()))
        interpolated_points = int(sum(int(np.sum(m)) for m in self.is_interpolated.values()))
        plateau_minutes = int(sum(int(np.sum(m)) for m in self.plateau_masks.values()))
        flatline_minutes = int(sum(int(np.sum(m)) for m in self.flatline_masks.values()))
        baseline_step_minutes = int(
            sum(int(np.sum(m)) for m in self.baseline_step_masks.values())
        )
        excluded_qc_minutes = int(
            sum(
                int(np.sum(self.is_valid_xyz[k] & (~self.is_qc_clean[k])))
                for k in self.is_qc_clean
            )
        )
        return {
            "qc_version": self.qc_version,
            "despiked_points": despiked_points,
            "interpolated_points": interpolated_points,
            "plateau_windows": len(self.plateau_intervals),
            "plateau_minutes": plateau_minutes,
            "flatline_windows": len(self.flatline_intervals),
            "flatline_minutes": flatline_minutes,
            "baseline_steps": len(self.baseline_step_events),
            "baseline_step_minutes": baseline_step_minutes,
            "excluded_qc_minutes": excluded_qc_minutes,
        }

    def to_report_dict(
        self,
        *,
        timestamps_iso: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Return detailed JSON-serializable QC report for artifacts and API responses."""
        per_station: dict[str, dict[str, int]] = {}
        for code in sorted(self.cleaned_xyz.keys()):
            per_station[code] = {
                "valid_xyz_points": int(np.sum(self.is_valid_xyz[code])),
                "despiked_points": int(np.sum(self.was_despiked[code])),
                "interpolated_points": int(np.sum(self.is_interpolated[code])),
                "plateau_minutes": int(np.sum(self.plateau_masks[code])),
                "flatline_minutes": int(np.sum(self.flatline_masks[code])),
                "baseline_step_minutes": int(np.sum(self.baseline_step_masks[code])),
                "qc_clean_points": int(np.sum(self.is_qc_clean[code])),
            }
        return {
            "qc_version": self.qc_version,
            "variation_step_policy": self.variation_step_policy,
            "summary": self.to_summary_dict(),
            "plateau_intervals": [
                iv.to_dict(timestamps_iso=timestamps_iso) for iv in self.plateau_intervals
            ],
            "flatline_intervals": [
                iv.to_dict(timestamps_iso=timestamps_iso) for iv in self.flatline_intervals
            ],
            "baseline_step_events": [ev.to_dict() for ev in self.baseline_step_events],
            "per_station": per_station,
        }


def _contiguous_true_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return [(start, end_exclusive), ...] for contiguous True runs in a 1D bool mask."""
    arr = np.asarray(mask, dtype=bool)
    if arr.size == 0 or not bool(np.any(arr)):
        return []
    padded = np.concatenate(([False], arr, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    return [(int(s), int(e)) for s, e in zip(starts, ends, strict=True)]


def _merge_short_gaps(mask: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill interior False runs of length <= max_gap with True."""
    out = np.asarray(mask, dtype=bool).copy()
    n = out.size
    if max_gap <= 0 or n == 0:
        return out
    for s, e in _contiguous_true_runs(~out):
        if s > 0 and e < n and (e - s) <= max_gap:
            out[s:e] = True
    return out


def _rolling_median_strided(
    arr: np.ndarray,
    window: int,
    *,
    step: int = 30,
    min_periods: int = 60,
) -> np.ndarray:
    """Fast strided rolling median interpolated linearly back onto length N."""
    vals = np.asarray(arr, dtype=np.float64)
    n = vals.size
    fin = np.isfinite(vals)
    if int(np.sum(fin)) < min_periods:
        return np.full(n, np.nan, dtype=np.float64)
    global_med = float(np.median(vals[fin]))
    if n <= window:
        return np.full(n, global_med, dtype=np.float64)

    half = max(1, window // 2)
    step = max(1, int(step))
    centers = list(range(0, n, step))
    if centers[-1] != n - 1:
        centers.append(n - 1)

    c_vals = np.full(len(centers), np.nan, dtype=np.float64)
    for idx, center in enumerate(centers):
        lo = max(0, center - half)
        hi = min(n, center + half + 1)
        seg = vals[lo:hi]
        fseg = seg[np.isfinite(seg)]
        if fseg.size >= min_periods:
            c_vals[idx] = float(np.median(fseg))

    good = np.isfinite(c_vals)
    if not bool(np.any(good)):
        return np.full(n, global_med, dtype=np.float64)
    centers_arr = np.asarray(centers, dtype=np.float64)
    return np.interp(np.arange(n, dtype=np.float64), centers_arr[good], c_vals[good])


def _compute_chunk_windows(
    n: int,
    chunk_minutes: int,
    overlap_minutes: int,
) -> list[tuple[int, int, int, int]]:
    """Return [(c_start, c_end, keep_lo, keep_hi), ...] tiling [0, n) with overlap."""
    if chunk_minutes < 3:
        raise ValueError(f"chunk_minutes must be >= 3, got {chunk_minutes}")
    if overlap_minutes < 0:
        raise ValueError(f"overlap_minutes must be >= 0, got {overlap_minutes}")
    if chunk_minutes <= 2 * overlap_minutes:
        raise ValueError(
            f"chunk_minutes ({chunk_minutes}) must exceed 2 * overlap_minutes ({2 * overlap_minutes})"
        )
    if n <= chunk_minutes:
        return [(0, n, 0, n)]

    windows: list[tuple[int, int, int, int]] = []
    keep_lo = 0
    while keep_lo < n:
        if keep_lo == 0:
            c_start = 0
            c_end = min(n, chunk_minutes)
            keep_hi = n if c_end >= n else chunk_minutes - overlap_minutes
        else:
            c_start = max(0, keep_lo - overlap_minutes)
            c_end = min(n, c_start + chunk_minutes)
            if c_end >= n:
                c_start = max(0, n - chunk_minutes)
                keep_hi = n
            else:
                keep_hi = c_end - overlap_minutes
        windows.append((c_start, c_end, keep_lo, keep_hi))
        keep_lo = keep_hi
    return windows


def despike_station_network(
    station_xyz: dict[str, np.ndarray],
    station_coords: dict[str, tuple[float, float]],
    *,
    min_jump_nT: float = 30.0,
    min_resid_nT: float = 50.0,
    mad_jump_mult: float = 12.0,
    mad_resid_mult: float = 20.0,
    hampel_z_thresh: float = 10.0,
    neighbor_confirm_nT: float = 15.0,
    neighbor_confirm_z: float = 8.0,
    n_neighbors: int = 3,
    mad_floor_nT: float = 0.5,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Vectorized-prefilter MAD/Hampel 1st-diff despiker with cross-station SC protection."""
    cleaned = {k: np.asarray(v, dtype=np.float64).copy() for k, v in station_xyz.items()}
    flags = {k: np.zeros(v.shape[0], dtype=bool) for k, v in cleaned.items()}
    if not cleaned:
        return cleaned, flags

    d1_map: dict[str, np.ndarray] = {}
    mad_map: dict[str, np.ndarray] = {}
    for code, xyz in cleaned.items():
        n_comp = xyz.shape[1]
        d1 = np.diff(xyz, axis=0, prepend=np.nan)
        mads = np.empty(n_comp, dtype=np.float64)
        for c in range(n_comp):
            col = d1[:, c]
            fin = col[np.isfinite(col)]
            if fin.size >= 10:
                med = float(np.median(fin))
                mads[c] = max(float(np.median(np.abs(fin - med))) * 1.4826, mad_floor_nT)
            else:
                mads[c] = mad_floor_nT
        d1_map[code] = d1
        mad_map[code] = mads

    station_list = sorted(cleaned.keys())
    for code in station_list:
        xyz = cleaned[code]
        n, n_comp = xyz.shape
        if n < 3:
            continue
        mad_vec = mad_map[code]
        lat1, lon1 = station_coords[code]
        dists = sorted(
            (haversine_km(lat1, lon1, station_coords[other][0], station_coords[other][1]), other)
            for other in station_list
            if other != code
        )
        neighbors = [other for _, other in dists[:n_neighbors]]

        # Vectorized prefilter over interior points t in [1, n - 2].
        prev_a = xyz[:-2]
        cur_a = xyz[1:-1]
        next_a = xyz[2:]
        fin3 = np.isfinite(prev_a) & np.isfinite(cur_a) & np.isfinite(next_a)
        d_in_a = cur_a - prev_a
        d_out_a = next_a - cur_a
        jump_thr_a = np.maximum(min_jump_nT, mad_jump_mult * mad_vec)[None, :]
        resid_thr_a = np.maximum(min_resid_nT, mad_resid_mult * mad_vec)[None, :]
        resid_a = np.abs(cur_a - 0.5 * (prev_a + next_a))
        cand_mask = (
            fin3
            & (d_in_a * d_out_a < 0.0)
            & (np.minimum(np.abs(d_in_a), np.abs(d_out_a)) > jump_thr_a)
            & (resid_a > resid_thr_a)
        )
        cand_indices = (np.flatnonzero(np.any(cand_mask, axis=1)) + 1).tolist()

        # Walk candidates in strictly ascending order, re-evaluating t+1 whenever t mutates xyz.
        ptr = 0
        n_cands = len(cand_indices)
        pending_next = -1
        while ptr < n_cands or pending_next != -1:
            if pending_next != -1 and (ptr >= n_cands or pending_next < cand_indices[ptr]):
                t = pending_next
                pending_next = -1
            elif pending_next != -1 and ptr < n_cands and pending_next == cand_indices[ptr]:
                t = cand_indices[ptr]
                ptr += 1
                pending_next = -1
            else:
                t = cand_indices[ptr]
                ptr += 1

            spiked_comps: list[int] = []
            for c in range(n_comp):
                prev_v, cur_v, next_v = xyz[t - 1, c], xyz[t, c], xyz[t + 1, c]
                if not (math.isfinite(prev_v) and math.isfinite(cur_v) and math.isfinite(next_v)):
                    continue
                d_in = cur_v - prev_v
                d_out = next_v - cur_v
                if d_in * d_out >= 0.0:
                    continue
                mad = float(mad_vec[c])
                if min(abs(d_in), abs(d_out)) <= max(min_jump_nT, mad_jump_mult * mad):
                    continue
                resid = abs(cur_v - 0.5 * (prev_v + next_v))
                if resid <= max(min_resid_nT, mad_resid_mult * mad):
                    continue
                win = xyz[max(0, t - 5) : min(n, t + 6), c]
                fin_w = win[np.isfinite(win)]
                if fin_w.size < 5:
                    continue
                w_med = float(np.median(fin_w))
                w_mad_raw = max(float(np.median(np.abs(fin_w - w_med))) * 1.4826, mad_floor_nT)
                z_raw = abs(cur_v - w_med) / w_mad_raw

                win_d1 = d1_map[code][max(1, t - 5) : min(n, t + 6), c]
                fin_d1 = win_d1[np.isfinite(win_d1)]
                if fin_d1.size >= 5:
                    d1_med = float(np.median(fin_d1))
                    w_mad_d1 = max(
                        float(np.median(np.abs(fin_d1 - d1_med))) * 1.4826,
                        mad_floor_nT,
                    )
                    z_d1 = resid / w_mad_d1
                else:
                    z_d1 = 0.0

                if z_raw > hampel_z_thresh or z_d1 > hampel_z_thresh:
                    spiked_comps.append(c)

            if not spiked_comps:
                continue

            confirmed_geophysical = False
            lo_t = max(0, t - 2)
            hi_t = min(n, t + 3)
            for nb in neighbors:
                nb_slice = np.abs(d1_map[nb][lo_t:hi_t, :])
                if not np.any(np.isfinite(nb_slice)):
                    continue
                nb_max_jump = float(np.nanmax(nb_slice))
                nb_max_z = float(np.nanmax(nb_slice / mad_map[nb][None, :]))
                if nb_max_jump > neighbor_confirm_nT and nb_max_z > neighbor_confirm_z:
                    confirmed_geophysical = True
                    break

            if not confirmed_geophysical:
                for c in range(n_comp):
                    prev_v, next_v = xyz[t - 1, c], xyz[t + 1, c]
                    if math.isfinite(prev_v) and math.isfinite(next_v):
                        cleaned[code][t, c] = 0.5 * (prev_v + next_v)
                flags[code][t] = True
                if t + 1 < n - 1:
                    pending_next = t + 1

    return cleaned, flags


def despike_station_network_chunked(
    station_xyz: dict[str, np.ndarray],
    station_coords: dict[str, tuple[float, float]],
    *,
    chunk_minutes: int = 10_080,
    overlap_minutes: int = 360,
    min_jump_nT: float = 30.0,
    min_resid_nT: float = 50.0,
    mad_jump_mult: float = 12.0,
    mad_resid_mult: float = 20.0,
    hampel_z_thresh: float = 10.0,
    neighbor_confirm_nT: float = 15.0,
    neighbor_confirm_z: float = 8.0,
    n_neighbors: int = 3,
    mad_floor_nT: float = 0.5,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Run ``despike_station_network`` in overlapping 7-day chunks for long series."""
    if not station_xyz:
        return {}, {}

    lengths = {k: np.asarray(v).shape[0] for k, v in station_xyz.items()}
    unique_lengths = set(lengths.values())
    if len(unique_lengths) != 1:
        raise ValueError(f"All stations must share series length, got {lengths}")
    n = next(iter(unique_lengths))

    if n <= chunk_minutes:
        return despike_station_network(
            station_xyz,
            station_coords,
            min_jump_nT=min_jump_nT,
            min_resid_nT=min_resid_nT,
            mad_jump_mult=mad_jump_mult,
            mad_resid_mult=mad_resid_mult,
            hampel_z_thresh=hampel_z_thresh,
            neighbor_confirm_nT=neighbor_confirm_nT,
            neighbor_confirm_z=neighbor_confirm_z,
            n_neighbors=n_neighbors,
            mad_floor_nT=mad_floor_nT,
        )

    windows = _compute_chunk_windows(n, chunk_minutes, overlap_minutes)
    out_cleaned = {k: np.asarray(v, dtype=np.float64).copy() for k, v in station_xyz.items()}
    out_flags = {k: np.zeros(n, dtype=bool) for k in out_cleaned}

    for c_start, c_end, keep_lo, keep_hi in windows:
        chunk_in = {k: arr[c_start:c_end] for k, arr in station_xyz.items()}
        chunk_cl, chunk_fl = despike_station_network(
            chunk_in,
            station_coords,
            min_jump_nT=min_jump_nT,
            min_resid_nT=min_resid_nT,
            mad_jump_mult=mad_jump_mult,
            mad_resid_mult=mad_resid_mult,
            hampel_z_thresh=hampel_z_thresh,
            neighbor_confirm_nT=neighbor_confirm_nT,
            neighbor_confirm_z=neighbor_confirm_z,
            n_neighbors=n_neighbors,
            mad_floor_nT=mad_floor_nT,
        )
        rel_lo = keep_lo - c_start
        rel_hi = keep_hi - c_start
        for code in out_cleaned:
            out_cleaned[code][keep_lo:keep_hi] = chunk_cl[code][rel_lo:rel_hi]
            out_flags[code][keep_lo:keep_hi] = chunk_fl[code][rel_lo:rel_hi]

    return out_cleaned, out_flags


def _select_plateau_neighbors(
    target: str,
    codes: Sequence[str],
    station_coords: dict[str, tuple[float, float]],
    mlats: dict[str, float],
    *,
    max_neighbor_km: float,
    n_neighbors: int,
) -> list[tuple[float, str]]:
    if target not in station_coords or n_neighbors <= 0:
        return []
    lat1, lon1 = station_coords[target]
    is_auroral = abs(mlats[target]) >= 60.0
    same_belt: list[tuple[float, str]] = []
    any_belt: list[tuple[float, str]] = []
    for other in codes:
        if other == target or other not in station_coords:
            continue
        dist_km = haversine_km(lat1, lon1, station_coords[other][0], station_coords[other][1])
        if dist_km <= max_neighbor_km:
            item = (dist_km, other)
            any_belt.append(item)
            if (abs(mlats[other]) >= 60.0) == is_auroral:
                same_belt.append(item)
    same_belt.sort()
    any_belt.sort()
    if len(same_belt) >= min(2, n_neighbors):
        return same_belt[:n_neighbors]
    seen = {code for _, code in same_belt}
    combined = list(same_belt)
    for item in any_belt:
        if item[1] not in seen:
            combined.append(item)
            seen.add(item[1])
        if len(combined) >= n_neighbors:
            break
    return combined[:n_neighbors]


def detect_instrumental_plateaus(
    station_xyz: dict[str, np.ndarray],
    station_f: dict[str, np.ndarray | None],
    station_coords: dict[str, tuple[float, float]],
    *,
    despiked_flags: dict[str, np.ndarray] | None = None,
    f_resid_thresh_nT: float = 25.0,
    f_window_min: int = 361,
    nb_resid_min_nT: float = 45.0,
    nb_resid_auroral_nT: float = 120.0,
    nb_mad_mult: float = 12.0,
    nb_agree_ratio: float = 0.30,
    max_neighbor_km: float = 1500.0,
    n_neighbors: int = 3,
    min_run_min: int = 2,
    merge_gap_min: int = 5,
    pad_edge_min: int = 2,
    chunk_minutes: int = 10_080,
    overlap_minutes: int = 360,
) -> tuple[dict[str, np.ndarray], list[QCInterval]]:
    """Detect multi-minute instrumental plateaus/dropouts via Channel A (F) and Channel B (neighbors)."""
    if not station_xyz:
        return {}, []

    codes = sorted(station_xyz.keys())
    lengths = {k: np.asarray(station_xyz[k]).shape[0] for k in codes}
    if len(set(lengths.values())) != 1:
        raise ValueError(f"All stations must share series length, got {lengths}")
    n = next(iter(lengths.values()))

    masks = {k: np.zeros(n, dtype=bool) for k in codes}
    if n < 2:
        return masks, []

    xyz_map = {k: np.asarray(station_xyz[k], dtype=np.float64) for k in codes}
    mlats = {
        k: geo_to_magnetic_dipole(station_coords[k][0], station_coords[k][1])[0]
        for k in codes
        if k in station_coords
    }

    # Precompute Channel B chunk windows once across all stations.
    chunk_windows = _compute_chunk_windows(n, chunk_minutes, overlap_minutes)
    chunk_dxyz_list: list[tuple[int, int, int, int, dict[str, np.ndarray]]] = []
    for c_start, c_end, keep_lo, keep_hi in chunk_windows:
        dxyz_chunk: dict[str, np.ndarray] = {}
        for k in codes:
            seg = xyz_map[k][c_start:c_end]
            fin_k = np.all(np.isfinite(seg), axis=1)
            if bool(np.any(fin_k)):
                med = np.median(seg[fin_k], axis=0)
                dxyz_chunk[k] = seg - med[None, :]
            else:
                dxyz_chunk[k] = np.full_like(seg, np.nan)
        chunk_dxyz_list.append((c_start, c_end, keep_lo, keep_hi, dxyz_chunk))

    intervals: list[QCInterval] = []
    for code in codes:
        xyz = xyz_map[code]
        xyz_fin = np.all(np.isfinite(xyz), axis=1)
        has_base = has_valid_baseline(xyz)
        desp = (
            np.asarray(despiked_flags[code], dtype=bool)
            if despiked_flags is not None and code in despiked_flags
            else np.zeros(n, dtype=bool)
        )

        # Channel A: vector-scalar consistency |(||XYZ|| - F) - ref_F|.
        mask_a = np.zeros(n, dtype=bool)
        drf = np.full(n, np.nan, dtype=np.float64)
        f_raw = station_f.get(code)
        f_arr = np.asarray(f_raw, dtype=np.float64) if f_raw is not None else None
        f_fin = np.isfinite(f_arr) if f_arr is not None else np.zeros(n, dtype=bool)
        f_cov = float(np.sum(f_fin & xyz_fin)) / max(int(np.sum(xyz_fin)), 1)
        min_valid_f = 120 if n >= 240 else max(10, n // 2)
        if f_arr is not None and has_base and int(np.sum(f_fin & xyz_fin)) >= min_valid_f:
            rf = np.full(n, np.nan, dtype=np.float64)
            both_fin = xyz_fin & f_fin
            rf[both_fin] = np.linalg.norm(xyz[both_fin], axis=1) - f_arr[both_fin]
            step_f = max(1, min(30, f_window_min // 6))
            ref_f = _rolling_median_strided(
                rf, window=f_window_min, step=step_f, min_periods=min_valid_f
            )
            valid_drf = both_fin & np.isfinite(ref_f)
            drf[valid_drf] = np.abs(rf[valid_drf] - ref_f[valid_drf])
            mask_a = valid_drf & (drf > f_resid_thresh_nT)

        # Channel B: cross-station residual against nearest belt-matched neighbors.
        mask_b = np.zeros(n, dtype=bool)
        max_e_arr = np.zeros(n, dtype=np.float64)
        comp_hits = np.zeros((n, 3), dtype=bool)
        comp_err = np.zeros((n, 3), dtype=np.float64)
        nb_amp_full = np.full(n, np.nan, dtype=np.float64)

        nbs = _select_plateau_neighbors(
            code,
            codes,
            station_coords,
            mlats,
            max_neighbor_km=max_neighbor_km,
            n_neighbors=n_neighbors,
        )
        if nbs:
            d_nn = nbs[0][0]
            nb_codes = [nb_code for _, nb_code in nbs]
            is_auroral = abs(mlats[code]) >= 60.0
            if is_auroral:
                base_thr = nb_resid_auroral_nT + max(0.0, d_nn - 600.0) * 0.15
            else:
                base_thr = nb_resid_min_nT + max(0.0, d_nn - 600.0) * 0.10

            for c_start, c_end, keep_lo, keep_hi, dxyz_chunk in chunk_dxyz_list:
                m = c_end - c_start
                nb_stack = np.stack([dxyz_chunk[nb] for nb in nb_codes], axis=0)
                fin_nb = np.all(np.isfinite(nb_stack), axis=2)
                nb_cnt = np.sum(fin_nb, axis=0)

                nb_med = np.full((m, 3), np.nan, dtype=np.float64)
                has_nb = nb_cnt > 0
                if bool(np.any(has_nb)):
                    nb_med[has_nb] = np.nanmedian(nb_stack[:, has_nb, :], axis=0)

                nb_amp = np.full(m, np.nan, dtype=np.float64)
                nb_amp[has_nb] = np.linalg.norm(nb_med[has_nb], axis=1)

                spread_vec = np.full(m, np.nan, dtype=np.float64)
                if len(nb_codes) >= 2:
                    has_2nb = nb_cnt >= 2
                    spread_vec[nb_cnt == 1] = 0.0
                    if bool(np.any(has_2nb)):
                        diffs_nb = nb_stack[:, has_2nb, :] - nb_med[None, has_2nb, :]
                        norms_nb = np.linalg.norm(diffs_nb, axis=2)
                        spread_vec[has_2nb] = np.nanmax(norms_nb, axis=0)
                else:
                    spread_vec[has_nb] = 0.0

                e_chunk = dxyz_chunk[code] - nb_med
                chunk_mask_b = np.zeros(m, dtype=bool)
                chunk_max_e = np.zeros(m, dtype=np.float64)
                chunk_comp_hits = np.zeros((m, 3), dtype=bool)
                chunk_comp_err = np.zeros((m, 3), dtype=np.float64)

                for comp in range(3):
                    ec = e_chunk[:, comp]
                    fin_ec = np.isfinite(ec)
                    if int(np.sum(fin_ec)) < min(30, m):
                        continue
                    med_e = float(np.median(ec[fin_ec]))
                    ec_c = np.abs(ec - med_e)
                    mad_e = max(float(np.median(ec_c[fin_ec])) * 1.4826, 0.5)
                    thr = max(base_thr, nb_mad_mult * mad_e)
                    agree_spread = np.isfinite(spread_vec) & (
                        spread_vec <= np.maximum(15.0, nb_agree_ratio * ec_c)
                    )
                    agree_calm = np.isfinite(nb_amp) & (
                        nb_amp <= np.maximum(35.0, 0.50 * ec_c)
                    )
                    hit = fin_ec & has_nb & (ec_c > thr) & agree_spread & agree_calm
                    chunk_mask_b |= hit
                    chunk_comp_hits[:, comp] = hit
                    ec_safe = np.where(fin_ec, ec_c, 0.0)
                    chunk_comp_err[:, comp] = ec_safe
                    chunk_max_e = np.maximum(chunk_max_e, ec_safe)

                rel_lo = keep_lo - c_start
                rel_hi = keep_hi - c_start
                mask_b[keep_lo:keep_hi] = chunk_mask_b[rel_lo:rel_hi]
                max_e_arr[keep_lo:keep_hi] = chunk_max_e[rel_lo:rel_hi]
                comp_hits[keep_lo:keep_hi] = chunk_comp_hits[rel_lo:rel_hi]
                comp_err[keep_lo:keep_hi] = chunk_comp_err[rel_lo:rel_hi]
                nb_amp_full[keep_lo:keep_hi] = nb_amp[rel_lo:rel_hi]

            # Localized F-dropout boost during maintenance intervals around despiked points.
            if f_arr is not None and has_base and f_cov >= 0.50 and bool(np.any(desp)):
                f_drop = xyz_fin & (~f_fin)
                for s, end_i in _contiguous_true_runs(f_drop):
                    if 1 <= (end_i - s) <= 180:
                        lo_w = max(0, s - 2)
                        hi_w = min(n, end_i + 2)
                        n_desp = int(np.sum(desp[lo_w:hi_w]))
                        seg_e = max_e_arr[s:end_i]
                        seg_nb = nb_amp_full[s:end_i]
                        has_boost_b = bool(
                            np.any(
                                np.isfinite(seg_nb)
                                & (seg_e > 30.0)
                                & (seg_nb <= np.maximum(35.0, 0.50 * seg_e))
                            )
                        )
                        if n_desp >= 2 or (
                            n_desp >= 1 and (has_boost_b or bool(np.any(mask_a[lo_w:hi_w])))
                        ):
                            mask_b[s:end_i] = True

        combined = mask_a | mask_b
        if not bool(np.any(combined)):
            continue

        merged = _merge_short_gaps(combined, merge_gap_min)
        final_mask = masks[code]
        for s, end_i in _contiguous_true_runs(merged):
            run_len = end_i - s
            adj_desp = bool(np.any(desp[max(0, s - 1) : min(n, end_i + 1)]))
            if run_len >= min_run_min or (run_len >= 1 and adj_desp):
                ps = max(0, s - pad_edge_min)
                pe = min(n, end_i + pad_edge_min)
                final_mask[ps:pe] = True

        for s, end_i in _contiguous_true_runs(final_mask):
            if bool(np.any(mask_a[s:end_i])):
                reason = "f_residual_plateau"
                channel = "F"
                drf_seg = drf[s:end_i]
                fin_seg = drf_seg[np.isfinite(drf_seg)]
                max_metric = float(np.max(fin_seg)) if fin_seg.size else 0.0
            else:
                reason = "neighbor_residual_plateau"
                hit_comps = [c for c in range(3) if bool(np.any(comp_hits[s:end_i, c]))]
                if len(hit_comps) == 1:
                    channel = ("X", "Y", "Z")[hit_comps[0]]
                elif len(hit_comps) > 1:
                    channel = "XYZ"
                else:
                    dom = int(np.argmax(np.max(comp_err[s:end_i], axis=0)))
                    channel = ("X", "Y", "Z")[dom]
                max_metric = float(np.max(max_e_arr[s:end_i])) if end_i > s else 0.0
            intervals.append(
                QCInterval(
                    station_iaga=code,
                    start_idx=s,
                    end_idx=end_i,
                    reason=reason,
                    max_metric_nT=max_metric,
                    channel=channel,
                )
            )

    return masks, intervals


def detect_flatlines(
    station_xyz: dict[str, np.ndarray],
    *,
    min_run_all3_min: int = 15,
    min_run_single_axis_min: int = 30,
    eps_nT: float = 1e-3,
) -> tuple[dict[str, np.ndarray], list[QCInterval]]:
    """Detect frozen 3-axis and 1-axis sensor flatline segments."""
    masks: dict[str, np.ndarray] = {}
    intervals: list[QCInterval] = []
    if not station_xyz:
        return masks, intervals

    for code in sorted(station_xyz.keys()):
        xyz = np.asarray(station_xyz[code], dtype=np.float64)
        n = xyz.shape[0]
        mask = np.zeros(n, dtype=bool)
        masks[code] = mask
        if n < 2:
            continue

        pair_fin = np.isfinite(xyz[:-1]) & np.isfinite(xyz[1:])
        d1 = np.abs(np.diff(xyz, axis=0))
        stuck = pair_fin & (d1 <= eps_nT)

        # Rule 1: simultaneous 3-axis freeze.
        all3 = np.all(stuck, axis=1)
        all3_spans: list[tuple[int, int]] = []
        for s, e in _contiguous_true_runs(all3):
            if (e - s) >= min_run_all3_min:
                end_incl = e + 1
                mask[s:end_incl] = True
                all3_spans.append((s, end_incl))
                intervals.append(
                    QCInterval(
                        station_iaga=code,
                        start_idx=s,
                        end_idx=end_incl,
                        reason="flatline",
                        max_metric_nT=float(np.max(d1[s:e])),
                        channel="XYZ",
                    )
                )

        # Rule 2: single-axis freeze while other axes vary normally (> 1.0 nT std sum).
        for c in range(3):
            others = [o for o in range(3) if o != c]
            for s, e in _contiguous_true_runs(stuck[:, c]):
                if (e - s) < min_run_single_axis_min:
                    continue
                end_incl = e + 1
                if any(s >= a_s and end_incl <= a_e for a_s, a_e in all3_spans):
                    continue
                other_std = 0.0
                for o in others:
                    seg_o = xyz[s:end_incl, o]
                    fin_o = seg_o[np.isfinite(seg_o)]
                    if fin_o.size >= 2:
                        other_std += float(np.std(fin_o))
                if other_std > 1.0:
                    mask[s:end_incl] = True
                    intervals.append(
                        QCInterval(
                            station_iaga=code,
                            start_idx=s,
                            end_idx=end_incl,
                            reason="flatline",
                            max_metric_nT=float(np.max(d1[s:e, c])),
                            channel=("X", "Y", "Z")[c],
                        )
                    )

    intervals.sort(key=lambda iv: (iv.station_iaga, iv.start_idx, iv.end_idx, iv.channel))
    return masks, intervals


def detect_baseline_steps(
    station_xyz: dict[str, np.ndarray],
    timestamps_unix_s: np.ndarray,
    station_coords: dict[str, tuple[float, float]],
    *,
    valid_mask: dict[str, np.ndarray] | None = None,
    step_thresh_nT: float = 25.0,
    min_night_points_per_day: int = 60,
    n_neighbors: int = 5,
    max_neighbor_km: float = 2500.0,
    neighbor_mad_ratio: float = 0.40,
    intra_night_mad_mult: float = 3.0,
) -> tuple[dict[str, np.ndarray], list[BaselineStepEvent]]:
    """Detect daily night-MLT baseline jumps invariant to global Dst/SYM-H storms."""
    if not station_xyz:
        return {}, []

    codes = sorted(station_xyz.keys())
    ts_s = np.asarray(timestamps_unix_s, dtype=np.float64)
    n = ts_s.size
    step_masks = {k: np.zeros(n, dtype=bool) for k in codes}
    if n == 0:
        return step_masks, []

    day_ids = np.floor(ts_s / 86_400.0).astype(np.int64)
    unique_days = np.unique(day_ids)
    if unique_days.size < 2:
        return step_masks, []

    day_strs = {
        int(d): datetime.fromtimestamp(int(d) * 86_400, tz=UTC).strftime("%Y-%m-%d")
        for d in unique_days
    }
    fallback_day_min = max(240, min_night_points_per_day)

    mlats: dict[str, float] = {}
    daily_meds: dict[str, dict[int, np.ndarray]] = {}
    daily_mads: dict[str, dict[int, np.ndarray]] = {}
    for code in codes:
        xyz = np.asarray(station_xyz[code], dtype=np.float64)
        if xyz.shape[0] != n:
            raise ValueError(
                f"Station {code} length {xyz.shape[0]} != timestamps length {n}"
            )
        if code not in station_coords:
            daily_meds[code] = {}
            daily_mads[code] = {}
            continue
        lat, lon = station_coords[code]
        mlats[code] = geo_to_magnetic_dipole(lat, lon)[0]
        mlt = compute_mlt_array(lat, lon, ts_s)
        night = (mlt >= 22.0) | (mlt <= 4.0)
        clean = np.all(np.isfinite(xyz), axis=1)
        if valid_mask is not None and code in valid_mask:
            clean &= np.asarray(valid_mask[code], dtype=bool)

        dmap: dict[int, np.ndarray] = {}
        mmap: dict[int, np.ndarray] = {}
        for d in unique_days:
            d_int = int(d)
            dsel = (day_ids == d_int) & clean
            nsel = dsel & night
            if int(np.sum(nsel)) >= min_night_points_per_day:
                pts = xyz[nsel]
            elif int(np.sum(dsel)) >= fallback_day_min:
                pts = xyz[dsel]
            else:
                continue
            med = np.median(pts, axis=0)
            mad = 1.4826 * np.median(np.abs(pts - med[None, :]), axis=0)
            dmap[d_int] = med
            mmap[d_int] = mad
        daily_meds[code] = dmap
        daily_mads[code] = mmap

    events: list[BaselineStepEvent] = []
    for code in codes:
        if code not in station_coords:
            continue
        dmap = daily_meds[code]
        mmap = daily_mads[code]
        valid_days = sorted(dmap.keys())
        if len(valid_days) < 2:
            continue

        lat1, lon1 = station_coords[code]
        is_auroral = abs(mlats[code]) >= 60.0
        same_belt: list[tuple[float, str]] = []
        any_belt: list[tuple[float, str]] = []
        for other in codes:
            if other == code or other not in station_coords:
                continue
            dist_km = haversine_km(lat1, lon1, station_coords[other][0], station_coords[other][1])
            if dist_km <= max_neighbor_km:
                item = (dist_km, other)
                any_belt.append(item)
                if (abs(mlats[other]) >= 60.0) == is_auroral:
                    same_belt.append(item)
        same_belt.sort()
        any_belt.sort()
        seen_nb = {nb for _, nb in same_belt}
        cand_nbs = [nb for _, nb in same_belt] + [
            nb for _, nb in any_belt if nb not in seen_nb
        ]

        boundary_resids: dict[int, np.ndarray] = {}
        for k in range(1, len(valid_days)):
            d_prev, d_curr = valid_days[k - 1], valid_days[k]
            dm_i = dmap[d_curr] - dmap[d_prev]
            used_nbs = [
                nb
                for nb in cand_nbs
                if d_prev in daily_meds[nb] and d_curr in daily_meds[nb]
            ][:n_neighbors]
            if not used_nbs:
                continue

            dm_nbs = np.stack(
                [daily_meds[nb][d_curr] - daily_meds[nb][d_prev] for nb in used_nbs],
                axis=0,
            )
            step_vec = np.zeros(3, dtype=np.float64)
            any_flagged = False
            for comp in range(3):
                nb_med = float(np.median(dm_nbs[:, comp]))
                resid = float(dm_i[comp] - nb_med)
                nb_mad = (
                    float(np.median(np.abs(dm_nbs[:, comp] - nb_med))) * 1.4826
                    if len(used_nbs) >= 2
                    else 0.0
                )
                intra_mad = max(float(mmap[d_prev][comp]), float(mmap[d_curr][comp]))
                nb_intra_mad = float(
                    np.median(
                        [
                            max(
                                float(daily_mads[nb][d_prev][comp]),
                                float(daily_mads[nb][d_curr][comp]),
                            )
                            for nb in used_nbs
                        ]
                    )
                )
                scale_floor = max(intra_mad, nb_intra_mad)
                if (
                    abs(resid) > step_thresh_nT
                    and abs(float(dm_i[comp])) > step_thresh_nT
                    and nb_mad <= max(10.0, neighbor_mad_ratio * abs(resid))
                    and abs(resid) > intra_night_mad_mult * scale_floor
                ):
                    any_flagged = True
                    step_vec[comp] = resid
                    events.append(
                        BaselineStepEvent(
                            station_iaga=code,
                            component=("X", "Y", "Z")[comp],
                            date_before=day_strs[d_prev],
                            date_after=day_strs[d_curr],
                            raw_step_nT=float(dm_i[comp]),
                            neighbor_median_step_nT=nb_med,
                            residual_step_nT=resid,
                            n_neighbors_used=len(used_nbs),
                        )
                    )
            if any_flagged:
                boundary_resids[k] = step_vec

        if not boundary_resids:
            continue

        # Partition valid_days into constant-offset segments and flag non-reference clusters.
        segments: list[tuple[list[int], np.ndarray]] = []
        cur_days = [valid_days[0]]
        cur_offset = np.zeros(3, dtype=np.float64)
        for k in range(1, len(valid_days)):
            if k in boundary_resids:
                segments.append((cur_days, cur_offset.copy()))
                cur_days = [valid_days[k]]
                cur_offset = cur_offset + boundary_resids[k]
            else:
                cur_days.append(valid_days[k])
        segments.append((cur_days, cur_offset.copy()))

        clusters: list[dict[str, Any]] = []
        for seg_idx, (seg_days, seg_off) in enumerate(segments):
            placed = False
            for cl in clusters:
                if float(np.max(np.abs(seg_off - cl["rep_offset"]))) <= step_thresh_nT:
                    cl["seg_indices"].append(seg_idx)
                    cl["days"].extend(seg_days)
                    placed = True
                    break
            if not placed:
                clusters.append(
                    {
                        "rep_offset": seg_off,
                        "seg_indices": [seg_idx],
                        "days": list(seg_days),
                    }
                )

        ref_cluster = max(
            clusters,
            key=lambda cl: (
                len(cl["days"]),
                len(cl["seg_indices"]),
                -min(cl["seg_indices"]),
            ),
        )
        ref_days = set(ref_cluster["days"])
        flagged_days = [d for d in valid_days if d not in ref_days]
        if flagged_days:
            step_masks[code][np.isin(day_ids, flagged_days)] = True

    return step_masks, events


def run_network_qc(
    station_xyz: dict[str, np.ndarray],
    station_coords: dict[str, tuple[float, float]],
    *,
    station_f: dict[str, np.ndarray | None] | None = None,
    station_valid: dict[str, np.ndarray] | None = None,
    timestamps_unix_s: np.ndarray | None = None,
    enable_despike: bool = True,
    max_interp_gap: int = 3,
    detect_flatlines_enabled: bool = True,
    detect_plateaus_enabled: bool = True,
    detect_steps_enabled: bool = True,
    variation_step_policy: str = "flag_qc_exclude",
    chunk_minutes: int = 10_080,
    overlap_minutes: int = 360,
) -> QCReport:
    """Run unified deterministic QC: despike -> short-gap interp -> flatlines -> plateaus -> steps."""
    codes = sorted(station_xyz.keys())
    if not codes:
        return QCReport(
            qc_version=QC_VERSION,
            cleaned_xyz={},
            is_valid_xyz={},
            is_interpolated={},
            was_despiked={},
            plateau_masks={},
            flatline_masks={},
            baseline_step_masks={},
            is_qc_clean={},
            plateau_intervals=[],
            flatline_intervals=[],
            baseline_step_events=[],
            variation_step_policy=variation_step_policy,
        )

    xyz_in: dict[str, np.ndarray] = {}
    valid_in: dict[str, np.ndarray] = {}
    for code in codes:
        arr = np.asarray(station_xyz[code], dtype=np.float64).copy()
        if station_valid is not None and code in station_valid:
            vm = np.asarray(station_valid[code], dtype=bool)
        else:
            vm = np.all(np.isfinite(arr), axis=1)
        arr[~vm] = np.nan
        xyz_in[code] = arr
        valid_in[code] = vm

    # Step 1: chunked cross-station despiking before short-gap interpolation.
    if enable_despike:
        despiked_xyz, was_despiked = despike_station_network_chunked(
            xyz_in,
            station_coords,
            chunk_minutes=chunk_minutes,
            overlap_minutes=overlap_minutes,
        )
    else:
        despiked_xyz = {k: v.copy() for k, v in xyz_in.items()}
        was_despiked = {k: np.zeros(v.shape[0], dtype=bool) for k, v in xyz_in.items()}

    # Step 2: short interior gap interpolation (<= max_interp_gap), keeping is_valid_xyz original.
    interp_xyz: dict[str, np.ndarray] = {}
    is_interpolated: dict[str, np.ndarray] = {}
    for code in codes:
        out_arr, interp_mask = interpolate_short_gaps(
            despiked_xyz[code], valid_in[code], max_gap=max_interp_gap
        )
        interp_xyz[code] = out_arr
        is_interpolated[code] = interp_mask

    # Step 3: flatline detection.
    if detect_flatlines_enabled:
        flatline_masks, flatline_intervals = detect_flatlines(interp_xyz)
    else:
        flatline_masks = {k: np.zeros(interp_xyz[k].shape[0], dtype=bool) for k in codes}
        flatline_intervals = []

    # Step 4: multi-minute instrumental plateau detection (do NOT linearly interpolate plateaus).
    f_map = station_f if station_f is not None else {k: None for k in codes}
    if detect_plateaus_enabled:
        plateau_masks, plateau_intervals = detect_instrumental_plateaus(
            interp_xyz,
            f_map,
            station_coords,
            despiked_flags=was_despiked,
            chunk_minutes=chunk_minutes,
            overlap_minutes=overlap_minutes,
        )
    else:
        plateau_masks = {k: np.zeros(interp_xyz[k].shape[0], dtype=bool) for k in codes}
        plateau_intervals = []

    # Step 5: inter-day night-MLT baseline step detection on plateau/flatline-free samples.
    if detect_steps_enabled and timestamps_unix_s is not None:
        step_valid_mask = {
            k: np.all(np.isfinite(interp_xyz[k]), axis=1)
            & (~flatline_masks[k])
            & (~plateau_masks[k])
            for k in codes
        }
        baseline_step_masks, baseline_step_events = detect_baseline_steps(
            interp_xyz,
            timestamps_unix_s,
            station_coords,
            valid_mask=step_valid_mask,
        )
    else:
        baseline_step_masks = {k: np.zeros(interp_xyz[k].shape[0], dtype=bool) for k in codes}
        baseline_step_events = []

    exclude_steps = variation_step_policy == "flag_qc_exclude"
    is_qc_clean: dict[str, np.ndarray] = {}
    for code in codes:
        clean = (
            np.all(np.isfinite(interp_xyz[code]), axis=1)
            & (~flatline_masks[code])
            & (~plateau_masks[code])
        )
        if exclude_steps:
            clean &= ~baseline_step_masks[code]
        is_qc_clean[code] = clean

    return QCReport(
        qc_version=QC_VERSION,
        cleaned_xyz=interp_xyz,
        is_valid_xyz=valid_in,
        is_interpolated=is_interpolated,
        was_despiked=was_despiked,
        plateau_masks=plateau_masks,
        flatline_masks=flatline_masks,
        baseline_step_masks=baseline_step_masks,
        is_qc_clean=is_qc_clean,
        plateau_intervals=plateau_intervals,
        flatline_intervals=flatline_intervals,
        baseline_step_events=baseline_step_events,
        variation_step_policy=variation_step_policy,
    )
