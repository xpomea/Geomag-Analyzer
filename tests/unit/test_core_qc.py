"""Unit and calibration tests for unified QC core (backend/geomag_core/qc.py)."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np
import pandas as pd

import geomag_core as gc
from geomag_core.qc import (
    QC_VERSION,
    despike_station_network,
    despike_station_network_chunked,
    detect_baseline_steps,
    detect_flatlines,
    detect_instrumental_plateaus,
    run_network_qc,
)
from geomag_etl.config import DEFAULT_PROCESSED_DIR, DEFAULT_RAW_DIR, EPISODES
from geomag_etl.intermagnet import (
    _canonical_coords,
    align_day_record_to_episode,
    parse_iaga2002_file,
)


def _load_raw_oct2026_episodes():
    intermagnet_root = DEFAULT_RAW_DIR / "GeoMag Storms" / "INTERMAGNET_1min"
    min_files = sorted(intermagnet_root.rglob("*.min"))
    parsed = {}
    coord_hist: dict[str, list[tuple[str, float, float]]] = {}
    for p in min_files:
        rec = parse_iaga2002_file(p)
        fdate = rec.timestamps_utc[0].strftime("%Y-%m-%d")
        parsed[(rec.iaga_code, fdate)] = rec
        coord_hist.setdefault(rec.iaga_code, []).append((fdate, rec.lat_deg, rec.lon_deg))

    coords = {k: _canonical_coords(v) for k, v in coord_hist.items()}
    episodes_data = {}
    for ep in EPISODES:
        ep_ts = pd.date_range(ep.start_utc, ep.end_utc, freq="1min", tz="UTC")
        n_ep = len(ep_ts)
        raw_xyz: dict[str, np.ndarray] = {}
        raw_f: dict[str, np.ndarray] = {}
        raw_valid: dict[str, np.ndarray] = {}
        for code in sorted(coords.keys()):
            if not any((code, d) in parsed for d in ep.dates):
                continue
            xyz = np.full((n_ep, 3), np.nan, dtype=np.float64)
            f_arr = np.full(n_ep, np.nan, dtype=np.float64)
            valid = np.zeros(n_ep, dtype=bool)
            for d in ep.dates:
                rec = parsed.get((code, d))
                if rec is None:
                    continue
                pos = align_day_record_to_episode(ep_ts, rec, episode_id=ep.episode_id)
                xyz[pos, 0] = rec.x_nT
                xyz[pos, 1] = rec.y_nT
                xyz[pos, 2] = rec.z_nT
                f_arr[pos] = rec.f_scalar_nT
                valid[pos] = rec.is_valid_xyz
            raw_xyz[code] = xyz
            raw_f[code] = f_arr
            raw_valid[code] = valid
        episodes_data[ep.episode_id] = (ep_ts, raw_xyz, raw_f, raw_valid)
    return coords, episodes_data


def _load_processed_oct2026_coords() -> dict[str, tuple[float, float]]:
    conn = sqlite3.connect(str(DEFAULT_PROCESSED_DIR / "catalog.sqlite"))
    try:
        st = pd.read_sql_query(
            "SELECT iaga_code, lat_deg, lon_deg FROM stations WHERE station_type = 'magnetometer'",
            conn,
        )
    finally:
        conn.close()
    return {
        str(row.iaga_code): (float(row.lat_deg), float(row.lon_deg))
        for row in st.itertuples()
    }


def test_oct2026_despiker_bitwise_parity():
    coords, episodes_data = _load_raw_oct2026_episodes()
    total_spikes = 0
    for ep in EPISODES:
        _, raw_xyz, _, _ = episodes_data[ep.episode_id]
        cl_vec, fl_vec = despike_station_network(raw_xyz, coords)
        cl_chk, fl_chk = despike_station_network_chunked(raw_xyz, coords)

        proc_df = pd.read_parquet(DEFAULT_PROCESSED_DIR / "geomag" / f"{ep.episode_id}.parquet")
        for code in sorted(raw_xyz.keys()):
            sub = proc_df[proc_df["station_iaga"] == code].sort_values("timestamp_utc")
            proc_flags = sub["was_despiked"].to_numpy(dtype=bool)
            assert np.array_equal(fl_vec[code], proc_flags), f"Flag mismatch on {ep.episode_id}/{code}"
            assert np.array_equal(fl_chk[code], proc_flags)
            assert np.array_equal(cl_vec[code], cl_chk[code], equal_nan=True)

            # On non-interpolated finite rows, cleaned XYZ must match processed parquet bit-for-bit.
            non_interp = ~sub["is_interpolated"].to_numpy(dtype=bool)
            proc_xyz = sub[["x_nT", "y_nT", "z_nT"]].to_numpy(dtype=np.float64)
            assert np.array_equal(
                cl_vec[code][non_interp], proc_xyz[non_interp], equal_nan=True
            ), f"Cleaned XYZ mismatch on {ep.episode_id}/{code}"
            total_spikes += int(np.sum(fl_vec[code]))

    assert total_spikes == 10


def test_chunked_despiker_parity_speed_and_mad_stability():
    # 1) Short series parity: chunked vs non-chunked when n <= chunk_minutes
    rng = np.random.default_rng(42)
    n_short = 2880
    t_s = np.arange(n_short, dtype=np.float64)
    coords = {
        f"S{i:02d}": (50.0 + 0.3 * i, 15.0 + 0.3 * i)
        for i in range(4)
    }
    xyz_short = {}
    for i, code in enumerate(sorted(coords)):
        arr = np.column_stack(
            [
                20000.0 + 5.0 * np.sin(t_s / 30.0) + rng.normal(0.0, 0.3, n_short),
                500.0 + 5.0 * np.cos(t_s / 30.0) + rng.normal(0.0, 0.3, n_short),
                44000.0 + rng.normal(0.0, 0.2, n_short),
            ]
        )
        if i == 0:
            arr[600, 2] -= 400.0
            arr[1400, 0] += 350.0
        xyz_short[code] = arr

    cl_a, fl_a = despike_station_network(xyz_short, coords)
    cl_b, fl_b = despike_station_network_chunked(xyz_short, coords, chunk_minutes=10_080)
    for code in coords:
        assert np.array_equal(fl_a[code], fl_b[code])
        assert np.array_equal(cl_a[code], cl_b[code], equal_nan=True)

    # 2) MAD stability on 90% quiet + 10% stormy 21-day series (30,240 min)
    n_long = 30_240
    t_l = np.arange(n_long, dtype=np.float64)
    xyz_mixed = {}
    for i, code in enumerate(sorted(coords)):
        quiet = rng.normal(0.0, 0.2, size=(n_long, 3))
        # Last 10% is active storm (~3024 min) with realistic 15 nT/min ULF waves
        storm_mask = t_l >= 27_216
        quiet[storm_mask, 0] += 80.0 * np.sin(t_l[storm_mask] / 6.0)
        quiet[storm_mask, 1] += 60.0 * np.cos(t_l[storm_mask] / 6.0)
        arr = np.column_stack([20000.0, 500.0, 44000.0]) + quiet
        xyz_mixed[code] = arr

    # Inject single-station spikes in quiet part, near chunk seam (9720), and in storm part
    spike_idx = [1500, 9720, 29000]
    for idx in spike_idx:
        xyz_mixed["S00"][idx, 2] -= 450.0

    cl_mix, fl_mix = despike_station_network_chunked(
        xyz_mixed, coords, chunk_minutes=10_080, overlap_minutes=360
    )
    for idx in spike_idx:
        assert bool(fl_mix["S00"][idx]) is True
    # Must NOT have massive false triggers in stormy 10% window
    non_spike_storm = fl_mix["S00"][27_216:].copy()
    non_spike_storm[29000 - 27_216] = False
    assert int(np.sum(non_spike_storm)) == 0
    assert abs(cl_mix["S00"][9720, 2] - 44000.0) < 2.0

    # 3) Speed check on synthetic T = 150,000, N = 10 (< 5.0 s on CPU)
    n_bench = 150_000
    coords_10 = {f"B{i:02d}": (48.0 + 0.5 * i, 10.0 + 0.5 * i) for i in range(10)}
    xyz_10 = {
        code: np.column_stack(
            [
                np.full(n_bench, 20000.0) + rng.normal(0.0, 0.3, n_bench),
                np.full(n_bench, 500.0) + rng.normal(0.0, 0.3, n_bench),
                np.full(n_bench, 44000.0) + rng.normal(0.0, 0.3, n_bench),
            ]
        )
        for code in sorted(coords_10)
    }
    xyz_10["B00"][50_000, 2] += 500.0
    xyz_10["B03"][120_000, 0] -= 600.0
    t0 = time.perf_counter()
    _, fl_bench = despike_station_network_chunked(xyz_10, coords_10)
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"Chunked despiker took {elapsed:.2f}s (expected < 5s)"
    assert bool(fl_bench["B00"][50_000]) is True
    assert bool(fl_bench["B03"][120_000]) is True


def test_plateau_detector_synthetic_and_sc_auroral_protection():
    rng = np.random.default_rng(101)
    n = 1440
    t = np.arange(n, dtype=np.float64)
    # 3 mid-latitude stations within ~150 km and 2 auroral stations within ~200 km
    coords = {
        "MID0": (48.0, 16.0),
        "MID1": (48.5, 16.5),
        "MID2": (47.5, 15.5),
        "AUR0": (68.0, 19.0),
        "AUR1": (68.5, 20.0),
    }
    common_storm = np.zeros((n, 3), dtype=np.float64)
    # Global sudden commencement (+250 nT step at t=300..360)
    common_storm[300:360, 0] += 250.0

    xyz = {}
    f_map: dict[str, np.ndarray | None] = {}
    for code, (lat, _) in coords.items():
        base_vec = np.array([20000.0, 1000.0, 44000.0]) if lat < 60.0 else np.array([11000.0, 2000.0, 52000.0])
        arr = base_vec[None, :] + common_storm + rng.normal(0.0, 0.5, (n, 3))
        if lat >= 60.0:
            # Realistic correlated auroral substorm (-300 nT bay at t=900..1020)
            bay = -300.0 * np.exp(-0.5 * ((t - 960.0) / 25.0) ** 2)
            arr[:, 0] += bay
            arr[:, 2] += 0.4 * bay
        xyz[code] = arr
        f_map[code] = np.linalg.norm(arr, axis=1)

    # (a) Inject 60-min plateau with 80 nT vector-scalar mismatch on MID0 (F stays normal)
    xyz["MID0"][600:660, 2] -= 95.0  # ||XYZ|| shifts by ~-86 nT vs F
    # (b) Inject 10-min local fault (+120 nT) on MID1 with f=None
    f_map["MID1"] = None
    xyz["MID1"][1100:1110, 1] += 120.0

    masks, intervals = detect_instrumental_plateaus(xyz, f_map, coords)

    # (a) Caught MID0 via Channel A
    mid0_ivs = [iv for iv in intervals if iv.station_iaga == "MID0"]
    assert len(mid0_ivs) == 1
    assert mid0_ivs[0].reason == "f_residual_plateau"
    assert mid0_ivs[0].start_idx <= 600 and mid0_ivs[0].end_idx >= 660
    assert masks["MID0"][610:650].all()

    # (b) Caught MID1 via Channel B (no F)
    mid1_ivs = [iv for iv in intervals if iv.station_iaga == "MID1"]
    assert len(mid1_ivs) == 1
    assert mid1_ivs[0].reason == "neighbor_residual_plateau"
    assert mid1_ivs[0].start_idx <= 1100 and mid1_ivs[0].end_idx >= 1110
    assert masks["MID1"][1102:1108].all()

    # (c) Zero false triggers on synchronous SC (+250 nT) and correlated auroral substorm
    assert not np.any(masks["MID2"])
    assert not np.any(masks["MID0"][290:370])
    assert not np.any(masks["AUR0"])
    assert not np.any(masks["AUR1"])


def test_plateau_detector_catches_all_5_oct2026_anomalies_with_low_fpr():
    coords = _load_processed_oct2026_coords()
    known_targets = {
        ("storm_20261009_11", "VAL", "2026-10-09T09:19:00Z", "2026-10-09T10:42:00Z"): False,
        ("storm_20261021_23", "OTT", "2026-10-22T13:45:00Z", "2026-10-22T14:15:00Z"): False,
        ("storm_20261021_23", "MEA", "2026-10-23T17:54:00Z", "2026-10-23T18:43:00Z"): False,
        ("storm_20261021_23", "IZN", "2026-10-23T07:10:00Z", "2026-10-23T07:13:00Z"): False,
        ("storm_20261030_31", "IZN", "2026-10-30T07:16:00Z", "2026-10-30T07:19:00Z"): False,
    }

    total_clean_flagged = 0
    total_valid_samples = 0
    for ep in EPISODES:
        df = pd.read_parquet(DEFAULT_PROCESSED_DIR / "geomag" / f"{ep.episode_id}.parquet")
        station_xyz: dict[str, np.ndarray] = {}
        station_f: dict[str, np.ndarray | None] = {}
        desp_flags: dict[str, np.ndarray] = {}
        ts_ref = None
        for code, g in df.groupby("station_iaga"):
            g_sorted = g.sort_values("timestamp_utc")
            if ts_ref is None:
                ts_ref = g_sorted["timestamp_utc"].reset_index(drop=True)
            station_xyz[str(code)] = g_sorted[["x_nT", "y_nT", "z_nT"]].to_numpy(dtype=np.float64)
            station_f[str(code)] = g_sorted["f_scalar_nT"].to_numpy(dtype=np.float64)
            desp_flags[str(code)] = g_sorted["was_despiked"].to_numpy(dtype=bool)

        assert ts_ref is not None
        masks, _ = detect_instrumental_plateaus(
            station_xyz,
            station_f,
            coords,
            despiked_flags=desp_flags,
        )

        # Verify expected known anomalies in this episode
        target_mask_map = {code: np.zeros(len(ts_ref), dtype=bool) for code in station_xyz}
        for key in list(known_targets.keys()):
            k_ep, k_st, k_start, k_end = key
            if k_ep != ep.episode_id:
                continue
            win = (ts_ref >= pd.Timestamp(k_start)) & (ts_ref <= pd.Timestamp(k_end))
            win_arr = win.to_numpy(dtype=bool)
            target_mask_map[k_st] |= win_arr
            overlap = int(np.sum(masks[k_st] & win_arr))
            assert overlap >= min(2, int(np.sum(win_arr))), (
                f"Missed known plateau {key}: overlap={overlap}"
            )
            known_targets[key] = True

        for code, xyz in station_xyz.items():
            valid = np.all(np.isfinite(xyz), axis=1)
            total_valid_samples += int(np.sum(valid))
            # Count flagged minutes outside known target windows (with +-5 min margin)
            excl = target_mask_map[code]
            total_clean_flagged += int(np.sum(valid & masks[code] & (~excl)))

    assert all(known_targets.values())
    fpr = total_clean_flagged / max(total_valid_samples, 1)
    assert fpr < 0.001, f"Oct 2026 clean-minute plateau FPR too high: {fpr:.5f}"


def test_flatline_detector_3axis_and_1axis():
    rng = np.random.default_rng(7)
    n = 300
    s_norm = np.column_stack(
        [
            20000.0 + rng.normal(0.0, 2.0, n),
            1000.0 + rng.normal(0.0, 2.0, n),
            43000.0 + rng.normal(0.0, 2.0, n),
        ]
    )
    # 3-axis 15-min flatline (16 identical samples => 15 zero diffs)
    s_3ax = s_norm.copy()
    s_3ax[50:66, :] = [20010.0, 1005.0, 43020.0]
    # Short 10-min flatline must NOT trigger
    s_3ax[120:131, :] = [20010.0, 1005.0, 43020.0]

    # 1-axis 30-min flatline on Z (31 identical samples) while X and Y vary > 1 nT
    s_1ax = s_norm.copy()
    s_1ax[180:211, 2] = 43050.0

    masks, intervals = detect_flatlines(
        {"NORM": s_norm, "AX3": s_3ax, "AX1": s_1ax}
    )
    assert not np.any(masks["NORM"])
    assert masks["AX3"][50:66].all()
    assert not np.any(masks["AX3"][120:131])
    assert masks["AX1"][180:211].all()

    ax3_ivs = [iv for iv in intervals if iv.station_iaga == "AX3"]
    ax1_ivs = [iv for iv in intervals if iv.station_iaga == "AX1"]
    assert len(ax3_ivs) == 1 and ax3_ivs[0].channel == "XYZ"
    assert len(ax1_ivs) == 1 and ax1_ivs[0].channel == "Z"


def test_baseline_step_detector_synthetic_and_oct2026():
    rng = np.random.default_rng(2026)
    n_days = 10
    n = n_days * 1440
    t_start = pd.Timestamp("2026-06-01T00:00:00Z")
    ts_unix_s = np.arange(n, dtype=np.float64) * 60.0 + t_start.timestamp()

    coords = {
        "ST0": (46.0, 15.0),
        "ST1": (47.0, 16.0),
        "ST2": (45.5, 17.5),
        "ST3": (48.0, 14.0),
        "ST4": (46.5, 18.0),
    }

    # Global Dst = -120 nT storm drop affecting all stations from day 2..3
    dst = np.zeros(n, dtype=np.float64)
    dst[2 * 1440 : 4 * 1440] = -120.0

    xyz = {}
    for code in coords:
        xyz[code] = np.column_stack(
            [
                22000.0 + dst + rng.normal(0.0, 1.5, n),
                2000.0 + rng.normal(0.0, 1.5, n),
                42000.0 + rng.normal(0.0, 1.5, n),
            ]
        )

    # Inject +40 nT permanent step on ST0 starting day 5 (days 5..9 vs days 0..4)
    xyz["ST0"][5 * 1440 :, 1] += 40.0

    step_masks, events = detect_baseline_steps(xyz, ts_unix_s, coords)
    assert len(events) == 1
    assert events[0].station_iaga == "ST0"
    assert events[0].component == "Y"
    assert events[0].date_before == "2026-06-05"
    assert events[0].date_after == "2026-06-06"
    assert abs(events[0].residual_step_nT - 40.0) < 3.0
    # Must NOT fire on global Dst = -120 nT storm on days 2..3
    for other in ("ST1", "ST2", "ST3", "ST4"):
        assert not np.any(step_masks[other])
    assert not np.any(step_masks["ST0"][: 5 * 1440])
    assert step_masks["ST0"][5 * 1440 :].all()

    # Real concatenated Oct 2026 check: catches LON and SFS, 0 false triggers elsewhere
    oct_coords = _load_processed_oct2026_coords()
    dfs = [
        pd.read_parquet(DEFAULT_PROCESSED_DIR / "geomag" / f"{ep.episode_id}.parquet")
        for ep in EPISODES
    ]
    all_df = pd.concat(dfs, ignore_index=True)
    all_ts = pd.DatetimeIndex(sorted(all_df["timestamp_utc"].unique())).tz_convert("UTC")
    oct_ts_s = all_ts.as_unit("ns").astype("int64").to_numpy(dtype=np.float64) / 1e9
    oct_xyz: dict[str, np.ndarray] = {}
    for code in sorted(oct_coords):
        arr = np.full((len(all_ts), 3), np.nan, dtype=np.float64)
        sub = all_df[all_df["station_iaga"] == code]
        if len(sub):
            pos = all_ts.get_indexer(pd.DatetimeIndex(sub["timestamp_utc"]).tz_convert("UTC"))
            arr[pos] = sub[["x_nT", "y_nT", "z_nT"]].to_numpy(dtype=np.float64)
        oct_xyz[code] = arr

    oct_masks, oct_events = detect_baseline_steps(oct_xyz, oct_ts_s, oct_coords)
    step_stations = {ev.station_iaga for ev in oct_events}
    assert step_stations == {"LON", "SFS"}
    # LON steps on Oct 30-31; SFS steps on Oct 9-11
    assert not np.any(oct_masks["LON"][: 8 * 1440])
    assert oct_masks["LON"][8 * 1440 :].all()
    assert not np.any(oct_masks["SFS"][: 2 * 1440])
    assert oct_masks["SFS"][2 * 1440 : 5 * 1440].all()
    assert not np.any(oct_masks["SFS"][5 * 1440 :])


def test_run_network_qc_facade_and_json_report():
    rng = np.random.default_rng(11)
    n = 2880
    t_start = pd.Timestamp("2026-05-01T00:00:00Z")
    ts_idx = pd.date_range(t_start, periods=n, freq="1min", tz="UTC")
    ts_s = ts_idx.as_unit("ns").astype("int64").to_numpy(dtype=np.float64) / 1e9
    ts_iso = [t.isoformat().replace("+00:00", "Z") for t in ts_idx]

    coords = {"A": (50.0, 15.0), "B": (50.5, 15.5), "C": (49.5, 14.5)}
    xyz = {
        c: np.column_stack(
            [
                20000.0 + rng.normal(0.0, 0.5, n),
                1000.0 + rng.normal(0.0, 0.5, n),
                43000.0 + rng.normal(0.0, 0.5, n),
            ]
        )
        for c in coords
    }
    f_map = {c: np.linalg.norm(xyz[c], axis=1) for c in coords}

    # Inject 1-min gap (interpolated), 1-min spike, 20-min flatline, 30-min F plateau
    xyz["A"][100, :] = np.nan
    xyz["A"][300, 2] -= 500.0
    xyz["B"][500:520, :] = [20010.0, 1005.0, 43020.0]
    xyz["C"][900:930, 2] -= 100.0

    report = run_network_qc(
        xyz,
        coords,
        station_f=f_map,
        timestamps_unix_s=ts_s,
    )
    assert report.qc_version == QC_VERSION
    assert bool(report.is_interpolated["A"][100]) is True
    assert bool(report.is_valid_xyz["A"][100]) is False
    assert bool(report.was_despiked["A"][300]) is True
    assert not np.any(report.is_qc_clean["B"][500:520])
    assert not np.any(report.is_qc_clean["C"][900:930])
    # Multi-minute plateau must NOT be interpolated
    assert not np.any(report.is_interpolated["C"][900:930])

    summary = report.to_summary_dict()
    assert summary["despiked_points"] == 1
    assert summary["interpolated_points"] == 1
    assert summary["flatline_windows"] == 1
    assert summary["plateau_windows"] == 1

    full = report.to_report_dict(timestamps_iso=ts_iso)
    encoded = json.dumps(full, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["summary"] == summary
    assert decoded["plateau_intervals"][0]["start_utc"].endswith("Z")
    assert set(decoded["per_station"].keys()) == {"A", "B", "C"}
    assert isinstance(gc.QC_VERSION, str)
