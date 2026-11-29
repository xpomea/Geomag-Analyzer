"""Unit tests for generalized ETL parsers, deduplication d>q>p>v, and dynamic episodes."""

from __future__ import annotations

import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from geomag_etl.build import build_all
from geomag_etl.config import (
    DEFAULT_PROCESSED_DIR,
    DEFAULT_RAW_DIR,
    EPISODES,
    OMNI_HRO_COLUMNS,
    QUALITY_PRIORITY,
)
from geomag_etl.episodes import (
    align_omni_to_episode,
    align_oulu_to_episode,
    align_solar1_to_episode,
    group_dates_into_episode_specs,
)
from geomag_etl.import_episode import (
    EpisodeConflictError,
    EpisodeExistsError,
    import_custom_episode,
    main as import_episode_main,
)
from geomag_etl.intermagnet import (
    IagaDayRecord,
    deduplicate_iaga_records,
    infer_station_region,
    parse_iaga2002_file,
)
from geomag_etl.omni import parse_omni_any, parse_omni_hro_file
from geomag_etl.oulu import normalize_oulu_for_episode, parse_oulu_csv
from geomag_etl.solar_wind import parse_solar1_mag_csvs, parse_solar1_swips_csvs


def _make_dummy_iaga_record(
    iaga_code: str,
    date_str: str,
    quality_code: str,
    *,
    valid_count: int = 1440,
    lat_deg: float = 50.1,
    lon_deg: float = 4.6,
    with_spike: bool = False,
) -> IagaDayRecord:
    ts = pd.date_range(f"{date_str}T00:00:00Z", periods=1440, freq="1min", tz="UTC")
    x = np.full(1440, 20000.0, dtype=np.float64)
    y = np.full(1440, 500.0, dtype=np.float64)
    z = np.full(1440, 44000.0, dtype=np.float64)
    if with_spike:
        z[720] -= 600.0
    valid = np.ones(1440, dtype=bool)
    if valid_count < 1440:
        valid[valid_count:] = False
        x[~valid] = np.nan
        y[~valid] = np.nan
        z[~valid] = np.nan
    f = np.sqrt(x**2 + y**2 + z**2)
    return IagaDayRecord(
        iaga_code=iaga_code,
        station_name=f"{iaga_code} Station",
        source_of_data="Synthetic",
        lat_deg=lat_deg,
        lon_deg=lon_deg,
        elev_m=100.0,
        orig_format="XYZF",
        quality_code=quality_code,
        timestamps_utc=ts,
        x_nT=x,
        y_nT=y,
        z_nT=z,
        f_scalar_nT=f,
        is_valid_xyz=valid,
    )


def _write_synthetic_iaga_file(
    path: Path,
    *,
    iaga_code: str = "KAK",
    date_str: str = "2025-11-11",
    data_type: str = "Provisional",
    lat_deg: float = 36.23,
    lon_deg: float = 140.19,
    reported: str = "XYZF",
    x_val: float = 30000.0,
    y_val: float = -4000.0,
    z_val: float = 33000.0,
) -> Path:
    doy = pd.Timestamp(f"{date_str}T00:00:00Z").day_of_year
    lines = [
        f" Source of Data          Synthetic Observatory",
        f" Station Name            {iaga_code}",
        f" IAGA Code               {iaga_code}",
        f" Geodetic Latitude       {lat_deg:.3f}",
        f" Geodetic Longitude      {lon_deg:.3f}",
        f" Elevation               36",
        f" Reported                {reported}",
        f" Data Type               {data_type}",
        "DATE       TIME         DOY     "
        f"{iaga_code}X      {iaga_code}Y      {iaga_code}Z      {iaga_code}F",
    ]
    ts_all = pd.date_range(f"{date_str}T00:00:00Z", periods=1440, freq="1min", tz="UTC")
    f_val = math.sqrt(x_val**2 + y_val**2 + z_val**2)
    for ts in ts_all:
        lines.append(
            f"{ts:%Y-%m-%d} {ts:%H:%M:%S}.000 {doy:03d} "
            f"{x_val:9.2f} {y_val:9.2f} {z_val:9.2f} {f_val:9.2f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _format_omni_hro_line(
    ts: pd.Timestamp,
    *,
    bz_gsm: float = -12.5,
    flow_speed: float = 620.0,
    sym_h: int = -95,
    ae: int = 850,
) -> str:
    vals = {
        "year": ts.year,
        "doy": ts.day_of_year,
        "hour": ts.hour,
        "minute": ts.minute,
        "imf_spacecraft_id": 51,
        "sw_spacecraft_id": 51,
        "n_imf_points": 10,
        "n_plasma_points": 5,
        "percent_interp": 0,
        "timeshift_sec": 3200,
        "rms_timeshift_sec": 10,
        "rms_pfn": 0.12,
        "dbot1_sec": 120,
        "b_mag_nT": abs(bz_gsm) + 2.0,
        "bx_gse_nT": 1.0,
        "by_gse_nT": 2.0,
        "bz_gse_nT": bz_gsm,
        "by_gsm_nT": 2.1,
        "bz_gsm_nT": bz_gsm,
        "rms_b_scalar_nT": 0.2,
        "rms_b_vector_nT": 0.3,
        "flow_speed_kms": flow_speed,
        "vx_gse_kms": -flow_speed,
        "vy_gse_kms": 10.0,
        "vz_gse_kms": -5.0,
        "proton_n_cm3": 8.5,
        "proton_T_K": 120000.0,
        "pdyn_nPa": 5.4,
        "electric_field_mVm": 7.5,
        "plasma_beta": 0.9,
        "alfven_mach": 6.5,
        "sc_x_gse_re": 220.0,
        "sc_y_gse_re": 10.0,
        "sc_z_gse_re": -5.0,
        "bsn_x_gse_re": 14.0,
        "bsn_y_gse_re": 1.0,
        "bsn_z_gse_re": -1.0,
        "ae_nT": ae,
        "al_nT": -ae // 2,
        "au_nT": ae // 2,
        "sym_d_nT": -10,
        "sym_h_nT": sym_h,
        "asy_d_nT": 30,
        "asy_h_nT": 45,
        "pc_n_index": 3.5,
        "magnetosonic_mach": 5.2,
    }
    parts = []
    for name, width, kind, _ in OMNI_HRO_COLUMNS:
        v = vals[name]
        if kind == "int":
            parts.append(f"{int(v):{width}d}")
        elif name == "proton_T_K":
            parts.append(f"{float(v):{width}.0f}")
        elif name in ("flow_speed_kms", "vx_gse_kms", "vy_gse_kms", "vz_gse_kms", "electric_field_mVm", "alfven_mach", "magnetosonic_mach"):
            parts.append(f"{float(v):{width}.1f}")
        else:
            parts.append(f"{float(v):{width}.2f}")
    line = "".join(parts)
    assert len(line) == 299
    return line


def test_deduplicate_iaga_records_quality_priority_order_independent():
    assert QUALITY_PRIORITY == {"d": 4, "q": 3, "p": 2, "v": 1}

    # All 4 quality levels for (BEL, 2026-10-04) in every permutation -> strictly pick 'd'
    rec_d = (Path("bel20261004dmin.min"), _make_dummy_iaga_record("BEL", "2026-10-04", "d", valid_count=1400))
    rec_q = (Path("bel20261004qmin.min"), _make_dummy_iaga_record("BEL", "2026-10-04", "q", valid_count=1440))
    rec_p = (Path("bel20261004pmin.min"), _make_dummy_iaga_record("BEL", "2026-10-04", "p", valid_count=1440))
    rec_v = (Path("bel20261004vmin.min"), _make_dummy_iaga_record("BEL", "2026-10-04", "v", valid_count=1440))

    for perm in itertools.permutations([rec_d, rec_q, rec_p, rec_v]):
        selected, log = deduplicate_iaga_records(list(perm))
        win_path, win_rec = selected[("BEL", "2026-10-04")]
        assert win_rec.quality_code == "d"
        assert win_path.name == "bel20261004dmin.min"
        assert len(log) == 1
        assert log[0]["selected_quality"] == "d"

    # When 'd' absent, ('q', 'v') strictly picks 'q' regardless of order
    for perm in [(rec_v, rec_q), (rec_q, rec_v)]:
        selected_qv, _ = deduplicate_iaga_records(list(perm))
        assert selected_qv[("BEL", "2026-10-04")][1].quality_code == "q"

    # Same quality tier breaks tie by higher valid_vector_count
    rec_p_low = (Path("a_bel20261004pmin.min"), _make_dummy_iaga_record("BEL", "2026-10-04", "p", valid_count=1200))
    rec_p_high = (Path("z_bel20261004pmin.min"), _make_dummy_iaga_record("BEL", "2026-10-04", "p", valid_count=1430))
    selected_tie, _ = deduplicate_iaga_records([rec_p_low, rec_p_high])
    assert selected_tie[("BEL", "2026-10-04")][0].name == "z_bel20261004pmin.min"


def test_flat_directory_region_inference_and_safe_quality_fallback(tmp_path: Path):
    # Flat files without <Region>/<Station>/ directory structure
    p_kak = _write_synthetic_iaga_file(
        tmp_path / "kak20251111pmin.min",
        iaga_code="KAK",
        date_str="2025-11-11",
        data_type="Provisional",
        lat_deg=36.23,
        lon_deg=140.19,
    )
    p_short = _write_synthetic_iaga_file(
        tmp_path / "short.min",
        iaga_code="TST",
        date_str="2025-11-11",
        data_type="",
        lat_deg=53.5,
        lon_deg=-113.5,
    )
    p_eu = _write_synthetic_iaga_file(
        tmp_path / "custom_eu.min",
        iaga_code="EUT",
        date_str="2025-11-11",
        data_type="Quasi-definitive",
        lat_deg=48.2,
        lon_deg=16.4,
    )

    rec_kak = parse_iaga2002_file(p_kak)
    rec_short = parse_iaga2002_file(p_short)
    rec_eu = parse_iaga2002_file(p_eu)

    assert rec_kak.quality_code == "p"
    assert rec_short.quality_code == "v"  # safe fallback on short filename without Data Type
    assert rec_eu.quality_code == "q"

    assert infer_station_region(rec_kak.lat_deg, rec_kak.lon_deg, iaga_code=rec_kak.iaga_code, parent_hint=p_kak.parent.parent.name) == "Other"
    assert infer_station_region(rec_short.lat_deg, rec_short.lon_deg, iaga_code=rec_short.iaga_code, parent_hint=p_short.parent.parent.name) == "Canada"
    assert infer_station_region(rec_eu.lat_deg, rec_eu.lon_deg, iaga_code=rec_eu.iaga_code, parent_hint=p_eu.parent.parent.name) == "Europe"
    # Known Oct-2026 station resolves deterministically even with misleading parent_hint
    assert infer_station_region(50.1, 4.6, iaga_code="BEL", parent_hint="Downloads") == "Europe"
    assert infer_station_region(54.6, -113.3, iaga_code="MEA", parent_hint="Downloads") == "Canada"


def test_omni_and_oulu_generalized_arbitrary_dates(tmp_path: Path):
    # OMNI HRO ASCII on arbitrary date 2025-11-11 with date_to_episode_fn=None
    ts_list = [pd.Timestamp("2025-11-11T00:00:00Z") + pd.Timedelta(minutes=m) for m in range(10)]
    asc_path = tmp_path / "omni_20251111.asc"
    asc_path.write_text(
        "\n".join(_format_omni_hro_line(t, sym_h=-140, ae=1100) for t in ts_list) + "\n",
        encoding="utf-8",
    )
    omni_df = parse_omni_hro_file(asc_path, date_to_episode_fn=None)
    assert len(omni_df) == 10
    assert omni_df["episode_id"].isna().all()
    assert (omni_df["time_frame"] == "BSN").all()
    assert int(omni_df["sym_h_nT"].iloc[0]) == -140

    # parse_omni_any across .asc, .csv, .parquet
    csv_path = tmp_path / "omni.csv"
    omni_df.to_csv(csv_path, index=False)
    pq_path = tmp_path / "omni.parquet"
    omni_df.to_parquet(pq_path, index=False)
    assert len(parse_omni_any(asc_path)) == 10
    assert len(parse_omni_any(csv_path)) == 10
    assert len(parse_omni_any(pq_path)) == 10

    # OULU native CSV + semicolon comment CSV + normalize_oulu_for_episode on 2025-11-11
    ep_ts = pd.date_range("2025-11-11T00:00:00Z", "2025-11-11T23:59:00Z", freq="1min", tz="UTC")
    oulu_native = tmp_path / "OULU_NM_1min_20251111-20251111.csv"
    oulu_rows = ["# SGO Oulu NM", "Timestamp,FractionalDate,UncorrectedCountRate[cts/min],CorrectedCountRate[cts/min],Pressure[mbar]"]
    for idx, ts in enumerate(ep_ts):
        cnt = 6200.0 if idx < 600 else 6820.0  # +10% GLE spike
        oulu_rows.append(f"{ts:%Y-%m-%dT%H:%M:%SZ},{315 + idx / 1440:.6f},{cnt - 300:.1f},{cnt:.1f},1005.0")
    oulu_native.write_text("\n".join(oulu_rows) + "\n", encoding="utf-8")

    parsed_oulu = parse_oulu_csv(oulu_native)
    assert len(parsed_oulu) == 1440
    norm_oulu, baseline_cpm = normalize_oulu_for_episode(
        parsed_oulu, ep_ts, episode_id="storm_20251111", quiet_window_minutes=360
    )
    assert baseline_cpm == 6200.0
    assert math.isclose(float(norm_oulu["delta_n_pct"].iloc[700]), 10.0, abs_tol=1e-6)

    # Align helpers
    aligned_omni, has_omni = align_omni_to_episode(omni_df, ep_ts, episode_id="storm_20251111")
    assert has_omni is True and len(aligned_omni) == 1440
    aligned_oulu, b_out, has_oulu = align_oulu_to_episode(parsed_oulu, ep_ts, episode_id="storm_20251111")
    assert has_oulu is True and b_out == 6200.0 and len(aligned_oulu) == 1440

    # Parameterized SOLAR-1 helpers on empty csv_paths return empty/NaN cleanly
    mag_empty, _ = parse_solar1_mag_csvs(csv_paths=[], target_timestamps=ep_ts, episode_id="storm_20251111")
    swips_empty, _ = parse_solar1_swips_csvs(csv_paths=[])
    s1_aligned, has_s1 = align_solar1_to_episode(ep_ts, episode_id="storm_20251111", mag_df=mag_empty, swips_df=swips_empty)
    assert has_s1 is False and len(s1_aligned) == 1440


def test_group_dates_into_episode_specs():
    specs = group_dates_into_episode_specs(
        ["2025-11-12", "2025-11-10", "2025-11-17", "2025-11-11", "2025-11-16"]
    )
    assert len(specs) == 2
    assert specs[0].episode_id == "storm_20251110_12"
    assert specs[0].dates == ("2025-11-10", "2025-11-11", "2025-11-12")
    assert specs[0].n_minutes == 4320
    assert specs[1].episode_id == "storm_20251116_17"
    assert specs[1].dates == ("2025-11-16", "2025-11-17")
    assert specs[1].n_minutes == 2880

    # Explicit override collapses dates into one contiguous episode span
    single = group_dates_into_episode_specs(
        ["2025-11-10", "2025-11-12"],
        episode_id_override="custom_nov",
        label_override="Nov Storm",
    )
    assert len(single) == 1
    assert single[0].episode_id == "custom_nov"
    assert single[0].dates == ("2025-11-10", "2025-11-11", "2025-11-12")
    assert single[0].n_minutes == 4320


def test_build_all_oct2026_reproduces_reference_processed_dir(tmp_path: Path):
    out_dir = tmp_path / "processed_copy"
    summary = build_all(DEFAULT_RAW_DIR, out_dir, enable_despike=True)
    assert summary["stations_total"] == 50
    assert summary["availability_rows"] == 435
    assert summary["despiked_points"] == 10
    assert summary["f_only_missing_rows"] == 87_592

    for ep in EPISODES:
        ref_pq = pd.read_parquet(DEFAULT_PROCESSED_DIR / "geomag" / f"{ep.episode_id}.parquet")
        new_pq = pd.read_parquet(out_dir / "geomag" / f"{ep.episode_id}.parquet")
        assert list(new_pq.columns) == list(ref_pq.columns)
        pd.testing.assert_frame_equal(new_pq, ref_pq)

    for rel in (
        "solar_wind/omni_bsn_1min.parquet",
        "solar_wind/solar1_l1_1min.parquet",
        "cosmic_rays/oulu_nm_1min.parquet",
    ):
        ref_df = pd.read_parquet(DEFAULT_PROCESSED_DIR / rel)
        new_df = pd.read_parquet(out_dir / rel)
        pd.testing.assert_frame_equal(new_df, ref_df)


def _write_synthetic_iaga_series(
    path: Path,
    *,
    iaga_code: str,
    date_str: str,
    data_type: str,
    lat_deg: float,
    lon_deg: float,
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    z_arr: np.ndarray,
    f_arr: np.ndarray | None = None,
) -> Path:
    doy = pd.Timestamp(f"{date_str}T00:00:00Z").day_of_year
    lines = [
        " Source of Data          Synthetic Network",
        f" Station Name            {iaga_code}",
        f" IAGA Code               {iaga_code}",
        f" Geodetic Latitude       {lat_deg:.3f}",
        f" Geodetic Longitude      {lon_deg:.3f}",
        " Elevation               120",
        " Reported                XYZF",
        f" Data Type               {data_type}",
        "DATE       TIME         DOY     "
        f"{iaga_code}X      {iaga_code}Y      {iaga_code}Z      {iaga_code}F",
    ]
    ts_all = pd.date_range(f"{date_str}T00:00:00Z", periods=1440, freq="1min", tz="UTC")
    if f_arr is None:
        f_arr = np.sqrt(x_arr**2 + y_arr**2 + z_arr**2)
    for k, ts in enumerate(ts_all):
        lines.append(
            f"{ts:%Y-%m-%d} {ts:%H:%M:%S}.000 {doy:03d} "
            f"{x_arr[k]:9.2f} {y_arr[k]:9.2f} {z_arr[k]:9.2f} {f_arr[k]:9.2f}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _build_synthetic_2day_bundle(tmp_path: Path) -> dict[str, object]:
    rng = np.random.default_rng(777)
    min_dir = tmp_path / "raw_min"
    dates = ("2025-11-10", "2025-11-11")
    station_specs = {
        "ST0": (50.0, 15.0),
        "ST1": (50.4, 15.6),
        "ST2": (49.6, 14.4),
    }

    for st_code, (lat, lon) in station_specs.items():
        for d in dates:
            x = 20000.0 + rng.normal(0.0, 0.8, 1440)
            y = 1000.0 + rng.normal(0.0, 0.8, 1440)
            z = 44000.0 + rng.normal(0.0, 0.8, 1440)
            f = np.sqrt(x**2 + y**2 + z**2)

            if st_code == "ST0" and d == "2025-11-10":
                # Inject 1-min spike at minute 500
                z[500] -= 650.0
                # Write lower-quality 'v' file with a bad extra spike + higher-quality 'd' file
                _write_synthetic_iaga_series(
                    min_dir / "dup_v" / f"{st_code.lower()}{d.replace('-', '')}vmin.min",
                    iaga_code=st_code,
                    date_str=d,
                    data_type="Variation",
                    lat_deg=lat,
                    lon_deg=lon,
                    x_arr=x,
                    y_arr=y,
                    z_arr=z + 25.0,
                    f_arr=f,
                )
                _write_synthetic_iaga_series(
                    min_dir / "best_d" / f"{st_code.lower()}{d.replace('-', '')}dmin.min",
                    iaga_code=st_code,
                    date_str=d,
                    data_type="Definitive",
                    lat_deg=lat,
                    lon_deg=lon,
                    x_arr=x,
                    y_arr=y,
                    z_arr=z,
                    f_arr=f,
                )
            elif st_code == "ST0" and d == "2025-11-11":
                # Inject 20-min 3-axis flatline at minutes 300..319
                x[300:320] = 20005.0
                y[300:320] = 1005.0
                z[300:320] = 44005.0
                f[300:320] = math.sqrt(20005.0**2 + 1005.0**2 + 44005.0**2)
                _write_synthetic_iaga_series(
                    min_dir / f"{st_code.lower()}{d.replace('-', '')}qmin.min",
                    iaga_code=st_code,
                    date_str=d,
                    data_type="Quasi-definitive",
                    lat_deg=lat,
                    lon_deg=lon,
                    x_arr=x,
                    y_arr=y,
                    z_arr=z,
                    f_arr=f,
                )
            else:
                _write_synthetic_iaga_series(
                    min_dir / f"{st_code.lower()}{d.replace('-', '')}qmin.min",
                    iaga_code=st_code,
                    date_str=d,
                    data_type="Quasi-definitive",
                    lat_deg=lat,
                    lon_deg=lon,
                    x_arr=x,
                    y_arr=y,
                    z_arr=z,
                    f_arr=f,
                )

    ep_ts = pd.date_range("2025-11-10T00:00:00Z", "2025-11-11T23:59:00Z", freq="1min", tz="UTC")
    omni_asc = tmp_path / "omni_nov2025.asc"
    omni_asc.write_text(
        "\n".join(_format_omni_hro_line(ts, bz_gsm=-15.0, sym_h=-120) for ts in ep_ts) + "\n",
        encoding="utf-8",
    )

    oulu_csv = tmp_path / "OULU_NM_1min_20251110-20251111.csv"
    oulu_lines = [
        "Timestamp,FractionalDate,UncorrectedCountRate[cts/min],CorrectedCountRate[cts/min],Pressure[mbar]"
    ]
    for idx, ts in enumerate(ep_ts):
        cpm = 6100.0 if idx < 1800 else 6710.0
        oulu_lines.append(
            f"{ts:%Y-%m-%dT%H:%M:%SZ},{314 + idx / 1440:.6f},{cpm - 200:.1f},{cpm:.1f},1008.0"
        )
    oulu_csv.write_text("\n".join(oulu_lines) + "\n", encoding="utf-8")

    s1_mag = tmp_path / "solar1_imf_1min_20251110.csv"
    mag_df = pd.DataFrame(
        {
            "time_utc": [ts.isoformat().replace("+00:00", "Z") for ts in ep_ts],
            "bx_gse_nT": 2.0,
            "by_gse_nT": -3.0,
            "bz_gse_nT": -8.0,
            "bx_gsm_nT": 2.0,
            "by_gsm_nT": -2.5,
            "bz_gsm_nT": -9.5,
        }
    )
    mag_df.to_csv(s1_mag, index=False)

    s1_swips = tmp_path / "solar1_swips_proton_1min_20251110.csv"
    swips_df = pd.DataFrame(
        {
            "time_utc": [ts.isoformat().replace("+00:00", "Z") for ts in ep_ts],
            "proton_n_cm-3": 12.0,
            "proton_T_K": 150000.0,
            "vx_gse_kms": -550.0,
            "vy_gse_kms": 5.0,
            "vz_gse_kms": -4.0,
            "vx_gsm_kms": -550.0,
            "vy_gsm_kms": 4.0,
            "vz_gsm_kms": -3.0,
            "proton_dyn_pressure_Pa": 3.5e-9,
            "flags": 0,
        }
    )
    swips_df.to_csv(s1_swips, index=False)

    return {
        "min_dir": min_dir,
        "omni_asc": omni_asc,
        "oulu_csv": oulu_csv,
        "s1_mag": s1_mag,
        "s1_swips": s1_swips,
    }


def test_import_custom_episode_end_to_end_variants_and_guards(tmp_path: Path):
    inputs = _build_synthetic_2day_bundle(tmp_path)
    out_root = tmp_path / "custom_episodes"
    min_dir = inputs["min_dir"]
    assert isinstance(min_dir, Path)

    # (a) .min only
    res_a = import_custom_episode(
        "storm_20251110_11",
        "Nov 2025 Synthetic",
        [min_dir],
        out_root=out_root,
    )
    ep_dir = res_a.episode_dir
    assert (ep_dir / "geomag.parquet").is_file()
    assert (ep_dir / "qc_report.json").is_file()
    assert (ep_dir / "episode_manifest.json").is_file()
    assert not (ep_dir / "omni_bsn_1min.parquet").exists()
    assert not (ep_dir / "oulu_nm_1min.parquet").exists()
    assert not (ep_dir / "solar1_l1_1min.parquet").exists()

    manifest_a = json.loads((ep_dir / "episode_manifest.json").read_text(encoding="utf-8"))
    assert manifest_a["schema_version"] == "1.0"
    assert manifest_a["source"] == "custom"
    assert manifest_a["solar1_available"] is False
    assert manifest_a["omni_available"] is False
    assert manifest_a["oulu_available"] is False
    assert manifest_a["oulu_baseline_cpm"] is None
    assert manifest_a["dedup_resolved_count"] == 1
    assert re.match(r"^[0-9a-f]{64}$", manifest_a["content_sha256"])
    assert manifest_a["qc_summary"]["despiked_points"] >= 1
    assert manifest_a["qc_summary"]["flatline_windows"] >= 1
    assert manifest_a["n_minutes"] == 2880 and manifest_a["n_days"] == 2
    assert len(manifest_a["stations"]) == 3

    # Verify availability selected 'd' over 'v' and geomag.parquet schema + QC flags
    st0_day1_avail = [
        a for a in manifest_a["availability"]
        if a["station_iaga"] == "ST0" and a["file_date"] == "2025-11-10"
    ]
    assert len(st0_day1_avail) == 1 and st0_day1_avail[0]["quality_code"] == "d"

    pq_a = pd.read_parquet(ep_dir / "geomag.parquet")
    expected_cols = [
        "timestamp_utc",
        "station_iaga",
        "x_nT",
        "y_nT",
        "z_nT",
        "f_scalar_nT",
        "is_valid_xyz",
        "is_interpolated",
        "was_despiked",
        "is_qc_clean",
    ]
    assert list(pq_a.columns) == expected_cols
    st0_pq = pq_a[pq_a["station_iaga"] == "ST0"].sort_values("timestamp_utc").reset_index(drop=True)
    assert bool(st0_pq.loc[500, "was_despiked"]) is True
    assert not bool(st0_pq.loc[1440 + 305, "is_qc_clean"])

    qc_json = json.loads((ep_dir / "qc_report.json").read_text(encoding="utf-8"))
    assert len(qc_json["dedup_resolved"]) == 1
    assert qc_json["dedup_resolved"][0]["selected_quality"] == "d"

    # Security / validation guards
    with pytest.raises(ValueError, match="Invalid episode_id"):
        import_custom_episode("../evil", "Evil", [min_dir], out_root=out_root)
    with pytest.raises(ValueError, match="Invalid episode_id"):
        import_custom_episode("BadUpper", "Bad", [min_dir], out_root=out_root)
    with pytest.raises(EpisodeConflictError, match="built-in"):
        import_custom_episode("storm_20261009_11", "Conflict", [min_dir], out_root=out_root)
    with pytest.raises(EpisodeExistsError):
        import_custom_episode("storm_20251110_11", "Dup", [min_dir], out_root=out_root, overwrite=False)
    with pytest.raises(ValueError, match="max_days"):
        import_custom_episode("too_long_ep", "Long", [min_dir], out_root=out_root, max_days=1)

    # (b) Overwrite with .min + OMNI + OULU updates content_sha256 atomically
    res_b = import_custom_episode(
        "storm_20251110_11",
        "Nov 2025 + OMNI + OULU",
        [min_dir],
        omni_paths=[inputs["omni_asc"]],
        oulu_paths=[inputs["oulu_csv"]],
        out_root=out_root,
        overwrite=True,
    )
    assert res_b.manifest["omni_available"] is True
    assert res_b.manifest["oulu_available"] is True
    assert res_b.manifest["solar1_available"] is False
    assert res_b.manifest["oulu_baseline_cpm"] == 6100.0
    assert res_b.manifest["content_sha256"] != manifest_a["content_sha256"]
    assert (ep_dir / "omni_bsn_1min.parquet").is_file()
    assert (ep_dir / "oulu_nm_1min.parquet").is_file()
    assert any(st["iaga_code"] == "OULU" for st in res_b.manifest["stations"])

    # (c) CLI import with all 4 sources (.min + OMNI + OULU + SOLAR-1)
    rc = import_episode_main(
        [
            "--episode-id",
            "storm_20251110_all",
            "--label",
            "Full Bundle",
            "--min-dir",
            str(min_dir),
            "--omni",
            str(inputs["omni_asc"]),
            "--oulu",
            str(inputs["oulu_csv"]),
            "--solar1-mag",
            str(inputs["s1_mag"]),
            "--solar1-swips",
            str(inputs["s1_swips"]),
            "--out-root",
            str(out_root),
        ]
    )
    assert rc == 0
    full_dir = out_root / "storm_20251110_all"
    full_manifest = json.loads((full_dir / "episode_manifest.json").read_text(encoding="utf-8"))
    assert full_manifest["solar1_available"] is True
    assert full_manifest["omni_available"] is True
    assert full_manifest["oulu_available"] is True
    assert (full_dir / "solar1_l1_1min.parquet").is_file()

