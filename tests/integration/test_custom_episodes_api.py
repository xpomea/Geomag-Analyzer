"""Integration tests for custom episodes catalog merging, optional space weather, and U2.2 E2E."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from geomag_etl.config import OMNI_HRO_COLUMNS
from geomag_etl.import_episode import import_custom_episode


def _write_iaga_day(
    path: Path,
    *,
    iaga_code: str,
    date_str: str,
    data_type: str = "Provisional",
    lat_deg: float = 50.0,
    lon_deg: float = 15.0,
    x_offset: float = 0.0,
    phase_shift_rad: float = 0.0,
) -> Path:
    rng = np.random.default_rng(abs(hash((iaga_code, date_str, round(x_offset, 3)))) % (2**31))
    ts_all = pd.date_range(f"{date_str}T00:00:00Z", periods=1440, freq="1min", tz="UTC")
    t_min = np.arange(1440, dtype=np.float64)
    # Coherent Pc5 wave (~5 min period = 300 s) + small noise so Welch/WTC are significant
    wave_x = 18.0 * np.sin(2.0 * math.pi * t_min / 5.0 + phase_shift_rad)
    wave_y = 12.0 * np.cos(2.0 * math.pi * t_min / 5.0 + phase_shift_rad)
    x_arr = 20000.0 + x_offset + wave_x + rng.normal(0.0, 0.4, 1440)
    y_arr = 1000.0 + wave_y + rng.normal(0.0, 0.4, 1440)
    z_arr = 44000.0 + 3.0 * np.sin(2.0 * math.pi * t_min / 7.0) + rng.normal(0.0, 0.3, 1440)
    f_arr = np.sqrt(x_arr**2 + y_arr**2 + z_arr**2)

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
    for k, ts in enumerate(ts_all):
        lines.append(
            f"{ts:%Y-%m-%d} {ts:%H:%M:%S}.000 {doy:03d} "
            f"{x_arr[k]:9.2f} {y_arr[k]:9.2f} {z_arr[k]:9.2f} {f_arr[k]:9.2f}"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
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
        elif name in (
            "flow_speed_kms",
            "vx_gse_kms",
            "vy_gse_kms",
            "vz_gse_kms",
            "electric_field_mVm",
            "alfven_mach",
            "magnetosonic_mach",
        ):
            parts.append(f"{float(v):{width}.1f}")
        else:
            parts.append(f"{float(v):{width}.2f}")
    return "".join(parts)


def _create_synthetic_inputs(
    tmp_path: Path,
    *,
    dates: tuple[str, ...] = ("2025-11-10", "2025-11-11"),
    x_offset: float = 0.0,
) -> dict[str, Path]:
    min_dir = tmp_path / "min_inputs"
    stations = {
        "ST1": (50.4, 15.6, 0.0),
        "ST2": (49.6, 14.4, 0.4),
        "TST": (35.7, 139.7, 0.9),  # Region: Other (Japan)
    }
    for code, (lat, lon, ph) in stations.items():
        for d in dates:
            _write_iaga_day(
                min_dir / f"{code.lower()}{d.replace('-', '')}pmin.min",
                iaga_code=code,
                date_str=d,
                data_type="Provisional",
                lat_deg=lat,
                lon_deg=lon,
                x_offset=x_offset,
                phase_shift_rad=ph,
            )

    ep_ts = pd.date_range(f"{dates[0]}T00:00:00Z", f"{dates[-1]}T23:59:00Z", freq="1min", tz="UTC")
    omni_asc = tmp_path / "omni_custom.asc"
    omni_asc.write_text(
        "\n".join(_format_omni_hro_line(ts, bz_gsm=-14.0, sym_h=-110) for ts in ep_ts) + "\n",
        encoding="utf-8",
    )

    oulu_csv = tmp_path / "oulu_custom.csv"
    oulu_lines = [
        "Timestamp,FractionalDate,UncorrectedCountRate[cts/min],CorrectedCountRate[cts/min],Pressure[mbar]"
    ]
    for idx, ts in enumerate(ep_ts):
        cpm = 6100.0 if idx < 1200 else 6500.0
        oulu_lines.append(
            f"{ts:%Y-%m-%dT%H:%M:%SZ},{314 + idx / 1440:.6f},{cpm - 200:.1f},{cpm:.1f},1005.0"
        )
    oulu_csv.write_text("\n".join(oulu_lines) + "\n", encoding="utf-8")

    s1_mag = tmp_path / "solar1_mag.csv"
    pd.DataFrame(
        {
            "time_utc": [ts.isoformat().replace("+00:00", "Z") for ts in ep_ts],
            "bx_gse_nT": 2.0,
            "by_gse_nT": -3.0,
            "bz_gse_nT": -8.0,
            "bx_gsm_nT": 2.0,
            "by_gsm_nT": -2.5,
            "bz_gsm_nT": -9.5,
        }
    ).to_csv(s1_mag, index=False)

    s1_swips = tmp_path / "solar1_swips.csv"
    pd.DataFrame(
        {
            "time_utc": [ts.isoformat().replace("+00:00", "Z") for ts in ep_ts],
            "proton_n_cm-3": 10.0,
            "proton_T_K": 140000.0,
            "vx_gse_kms": -520.0,
            "vy_gse_kms": 5.0,
            "vz_gse_kms": -3.0,
            "vx_gsm_kms": -520.0,
            "vy_gsm_kms": 4.0,
            "vz_gsm_kms": -2.0,
            "proton_dyn_pressure_Pa": 3.2e-9,
            "flags": 0,
        }
    ).to_csv(s1_swips, index=False)

    return {
        "min_dir": min_dir,
        "omni_asc": omni_asc,
        "oulu_csv": oulu_csv,
        "s1_mag": s1_mag,
        "s1_swips": s1_swips,
    }


def test_catalog_merges_builtin_and_custom_and_ignores_corrupt_entries(
    make_test_client, tmp_path: Path
):
    inputs = _create_synthetic_inputs(tmp_path)
    custom_dir = tmp_path / "custom_episodes"

    import_custom_episode(
        "custom_nov_min_only",
        "Nov 2025 Min Only",
        [inputs["min_dir"]],
        out_root=custom_dir,
    )
    import_custom_episode(
        "custom_nov_with_omni",
        "Nov 2025 With OMNI",
        [inputs["min_dir"]],
        omni_paths=[inputs["omni_asc"]],
        out_root=custom_dir,
    )

    # Hidden dir, corrupt manifest, and built-in collision dir must be ignored safely
    hidden_dir = custom_dir / ".tmp_staging"
    hidden_dir.mkdir(parents=True)
    (hidden_dir / "episode_manifest.json").write_text("{}", encoding="utf-8")

    corrupt_dir = custom_dir / "corrupt_ep"
    corrupt_dir.mkdir(parents=True)
    (corrupt_dir / "episode_manifest.json").write_text("{not-json", encoding="utf-8")
    (corrupt_dir / "geomag.parquet").write_bytes(b"invalid")

    colliding_dir = custom_dir / "storm_20261009_11"
    colliding_dir.mkdir(parents=True)
    (colliding_dir / "episode_manifest.json").write_text(
        json.dumps(
            {
                "episode_id": "storm_20261009_11",
                "label": "Evil Override",
                "start_utc": "2026-10-09T00:00:00Z",
                "end_utc": "2026-10-11T23:59:00Z",
                "n_minutes": 4320,
                "n_days": 3,
            }
        ),
        encoding="utf-8",
    )
    (colliding_dir / "geomag.parquet").write_bytes(b"placeholder")

    client, _ = make_test_client(custom_episodes_dir=custom_dir)
    cat_resp = client.get("/api/catalog")
    assert cat_resp.status_code == 200
    cat = cat_resp.json()

    assert len(cat["episodes"]) == 6  # 4 built-in + 2 custom
    ep_by_id = {ep["episode_id"]: ep for ep in cat["episodes"]}

    assert ep_by_id["storm_20261009_11"]["source"] == "builtin"
    assert ep_by_id["storm_20261009_11"]["label"] != "Evil Override"
    assert ep_by_id["storm_20261009_11"]["solar1_available"] is True
    assert ep_by_id["storm_20261009_11"]["oulu_available"] is True
    assert ep_by_id["storm_20261009_11"]["qc_summary"] is None

    ep_min = ep_by_id["custom_nov_min_only"]
    assert ep_min["source"] == "custom"
    assert ep_min["omni_available"] is False
    assert ep_min["solar1_available"] is False
    assert ep_min["oulu_available"] is False
    assert isinstance(ep_min["qc_summary"], dict)

    ep_omni = ep_by_id["custom_nov_with_omni"]
    assert ep_omni["source"] == "custom"
    assert ep_omni["omni_available"] is True
    assert ep_omni["solar1_available"] is False
    assert ep_omni["oulu_available"] is False

    st_by_code = {st["iaga_code"]: st for st in cat["stations"]}
    assert len(st_by_code) == 53  # 50 built-in + ST1, ST2, TST
    assert st_by_code["TST"]["region"] == "Other"
    assert st_by_code["GCK"]["has_baseline"] is False
    assert st_by_code["OULU"]["station_type"] == "neutron_monitor"


def test_space_weather_optional_solar1_oulu_returns_200_never_422(
    make_test_client, tmp_path: Path
):
    inputs = _create_synthetic_inputs(tmp_path)
    custom_dir = tmp_path / "custom_episodes"

    import_custom_episode(
        "custom_nov_min_only",
        "Nov 2025 Min Only",
        [inputs["min_dir"]],
        out_root=custom_dir,
    )
    import_custom_episode(
        "custom_nov_with_omni",
        "Nov 2025 With OMNI",
        [inputs["min_dir"]],
        omni_paths=[inputs["omni_asc"]],
        out_root=custom_dir,
    )
    import_custom_episode(
        "custom_nov_full",
        "Nov 2025 Full",
        [inputs["min_dir"]],
        omni_paths=[inputs["omni_asc"]],
        oulu_paths=[inputs["oulu_csv"]],
        solar1_mag_paths=[inputs["s1_mag"]],
        solar1_swips_paths=[inputs["s1_swips"]],
        out_root=custom_dir,
    )

    client, _ = make_test_client(custom_episodes_dir=custom_dir)

    # (1) Custom episode without SOLAR-1, OMNI, or OULU -> HTTP 200 across all shift modes
    for shift_mode in ("l1_raw", "ballistic_auto", "manual"):
        params = {"episode_id": "custom_nov_min_only", "solar1_shift": shift_mode}
        if shift_mode == "manual":
            params["manual_lag_min"] = 45.0
        r = client.get("/api/timeseries/space-weather", params=params)
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["solar1"]["available"] is False
        assert body["solar1"]["series"] == {}
        assert body["solar1"]["warning"]
        assert len(body["solar1"]["timestamps_utc"]) == 2880
        assert body["omni"]["available"] is False
        assert "Oct 4-5" not in body["omni"]["warning"]
        assert body["oulu"]["available"] is False
        assert body["oulu"]["baseline_cpm"] is None
        assert body["oulu"]["warning"]
        assert len(body["oulu"]["delta_n_pct"]) == 2880

    # (2) Custom episode with OMNI only -> HTTP 200, OMNI populated, SOLAR-1 & OULU unavailable
    r_omni = client.get(
        "/api/timeseries/space-weather",
        params={
            "episode_id": "custom_nov_with_omni",
            "solar1_shift": "ballistic_auto",
            "start_utc": "2025-11-10T00:00:00Z",
            "end_utc": "2025-11-10T05:59:00Z",
        },
    )
    assert r_omni.status_code == 200, r_omni.text
    sw_omni = r_omni.json()
    assert sw_omni["solar1"]["available"] is False
    assert sw_omni["oulu"]["available"] is False
    assert sw_omni["omni"]["available"] is True
    assert len(sw_omni["omni"]["timestamps_utc"]) == 360
    assert sw_omni["omni"]["series"]["sym_h_nT"][0] == -110.0
    assert sw_omni["omni"]["series"]["bz_gsm_nT"][0] == -14.0

    # (3) Custom episode with all 4 sources -> HTTP 200, all available
    r_full = client.get(
        "/api/timeseries/space-weather",
        params={"episode_id": "custom_nov_full", "solar1_shift": "ballistic_auto"},
    )
    assert r_full.status_code == 200, r_full.text
    sw_full = r_full.json()
    assert sw_full["solar1"]["available"] is True
    assert sw_full["solar1"]["time_frame"] == "L1_shifted_ballistic_auto"
    assert sw_full["omni"]["available"] is True
    assert sw_full["oulu"]["available"] is True
    assert sw_full["oulu"]["baseline_cpm"] == 6100.0


def test_u22_e2e_import_analyze_wtc_overwrite_cache_and_delete(make_test_client, tmp_path: Path):
    from geomag_api.cache import CacheManager, utc_now_iso

    client, settings = make_test_client(max_workers=1)
    assert settings.custom_episodes_dir is not None

    inputs_v1 = _create_synthetic_inputs(tmp_path / "v1", x_offset=0.0)
    min_files_v1 = sorted(inputs_v1["min_dir"].glob("*.min"))
    assert len(min_files_v1) == 6

    # 1) Validation & conflict guards
    r_bad_id = client.post(
        "/api/episodes/import",
        data={"episode_id": "../evil", "label": "Evil"},
        files=[("min_files", (min_files_v1[0].name, min_files_v1[0].read_bytes(), "text/plain"))],
    )
    assert r_bad_id.status_code == 400

    r_bad_upper = client.post(
        "/api/episodes/import",
        data={"episode_id": "BadUpper", "label": "Bad"},
        files=[("min_files", (min_files_v1[0].name, min_files_v1[0].read_bytes(), "text/plain"))],
    )
    assert r_bad_upper.status_code == 400

    r_no_files = client.post(
        "/api/episodes/import",
        data={"episode_id": "empty_upload", "label": "Empty"},
    )
    assert r_no_files.status_code == 400

    r_builtin_collision = client.post(
        "/api/episodes/import",
        data={"episode_id": "storm_20261009_11", "label": "Collision"},
        files=[("min_files", (min_files_v1[0].name, min_files_v1[0].read_bytes(), "text/plain"))],
    )
    assert r_builtin_collision.status_code == 409

    # 2) Multipart import (.min with path-traversal filename sanitized + OMNI, no SOLAR-1/OULU)
    upload_files_v1 = [
        ("min_files", (f"..\\nested\\{p.name}", p.read_bytes(), "text/plain"))
        for p in min_files_v1
    ]
    upload_files_v1.append(
        (
            "omni_files",
            (inputs_v1["omni_asc"].name, inputs_v1["omni_asc"].read_bytes(), "text/plain"),
        )
    )
    r_imp = client.post(
        "/api/episodes/import",
        data={"episode_id": "custom_e2e_nov", "label": "E2E Nov Custom"},
        files=upload_files_v1,
    )
    assert r_imp.status_code == 200, r_imp.text
    imp_body = r_imp.json()
    assert imp_body["episode"]["episode_id"] == "custom_e2e_nov"
    assert imp_body["episode"]["source"] == "custom"
    assert imp_body["episode"]["omni_available"] is True
    assert imp_body["episode"]["solar1_available"] is False
    assert imp_body["episode"]["oulu_available"] is False
    assert imp_body["stations_count"] == 3
    assert imp_body["files_parsed"] == 6

    # 3) Catalog & QC report endpoints
    cat = client.get("/api/catalog").json()
    assert len(cat["episodes"]) == 5
    assert len(cat["stations"]) == 53
    st_by_code = {s["iaga_code"]: s for s in cat["stations"]}
    assert st_by_code["TST"]["region"] == "Other"

    r_qc_custom = client.get("/api/episodes/custom_e2e_nov/qc")
    assert r_qc_custom.status_code == 200
    assert r_qc_custom.json()["source"] == "custom"
    assert "summary" in r_qc_custom.json()

    r_qc_builtin = client.get("/api/episodes/storm_20261009_11/qc")
    assert r_qc_builtin.status_code == 200
    assert r_qc_builtin.json()["source"] == "builtin"
    assert r_qc_builtin.json()["qc_report_available"] is False

    # 4) Timeseries, Polarization, Welch Pair (Phase 1 cache) on custom episode
    r_geo = client.get(
        "/api/timeseries/geomag",
        params={"episode_id": "custom_e2e_nov", "station_iaga": "TST"},
    )
    assert r_geo.status_code == 200
    assert r_geo.json()["available"] is True
    assert len(r_geo.json()["timestamps_utc"]) == 2880

    r_sw = client.get(
        "/api/timeseries/space-weather",
        params={"episode_id": "custom_e2e_nov", "solar1_shift": "ballistic_auto"},
    )
    assert r_sw.status_code == 200
    assert r_sw.json()["solar1"]["available"] is False
    assert r_sw.json()["oulu"]["available"] is False
    assert r_sw.json()["omni"]["available"] is True

    r_pol = client.post(
        "/api/polarization",
        json={
            "episode_id": "custom_e2e_nov",
            "station_iaga": "TST",
            "method": "welch",
            "band": "Pc5",
            "step_samples": 120,
        },
    )
    assert r_pol.status_code == 200, r_pol.text
    assert r_pol.json()["is_valid"] is True

    pair_req = {
        "episode_id": "custom_e2e_nov",
        "station_i": "ST1",
        "station_j": "TST",
        "component": "X",
        "band": "Pc5",
        "window_samples": 360,
        "step_samples": 60,
    }
    r_pair1 = client.post("/api/cross/welch/pair", json=pair_req)
    assert r_pair1.status_code == 200, r_pair1.text
    assert r_pair1.json()["available"] is True
    assert r_pair1.json()["cache_hits"] == {"ST1": False, "TST": False}
    assert any(r_pair1.json()["is_significant"])

    r_pair2 = client.post("/api/cross/welch/pair", json=pair_req)
    assert r_pair2.status_code == 200
    assert r_pair2.json()["cache_hits"] == {"ST1": True, "TST": True}

    # 5) Tier 3 WTC spawn worker on custom episode + WebSocket + cache hit
    wtc_req = {
        "episode_id": "custom_e2e_nov",
        "station_i": "ST1",
        "station_j": "TST",
        "component": "X",
        "coord_frame": "XYZ",
        "period_min_sec": 120.0,
        "period_max_sec": 1800.0,
        "dj": 1.0 / 8.0,
        "gap_policy": "subsegments",
        "n_surrogates": 10,
        "seed": 11,
        "start_utc": "2025-11-10T00:00:00Z",
        "end_utc": "2025-11-10T11:59:00Z",
    }
    r_wtc1 = client.post("/api/jobs/wtc", json=wtc_req)
    assert r_wtc1.status_code == 200, r_wtc1.text
    job1 = r_wtc1.json()
    assert job1["cache_hit"] is False
    wtc_cache_key_v1 = job1["cache_key"]

    ws_frames = []
    with client.websocket_connect(f"/ws/jobs/{job1['job_id']}") as ws:
        while True:
            msg = ws.receive_json()
            ws_frames.append(msg)
            if msg["status"] in ("completed", "cached", "failed", "cancelled"):
                break
    assert ws_frames[-1]["status"] == "completed", ws_frames[-1]

    r_wtc_res = client.get(f"/api/jobs/{job1['job_id']}/result", params={"stride": 4})
    assert r_wtc_res.status_code == 200
    assert len(r_wtc_res.json()["timestamps_utc"]) == 720 // 4
    assert len(r_wtc_res.json()["wtc_sig95"]) > 0

    r_wtc_hit = client.post("/api/jobs/wtc", json=wtc_req)
    assert r_wtc_hit.status_code == 200
    assert r_wtc_hit.json()["cache_hit"] is True
    assert r_wtc_hit.json()["status"] == "cached"

    # Verify built-in episode cache key does NOT include episode_sha256
    r_builtin_pair = client.post(
        "/api/cross/welch/pair",
        json={
            "episode_id": "storm_20261004_05",
            "station_i": "BEL",
            "station_j": "WNG",
            "component": "X",
            "band": "Pc5",
            "window_samples": 360,
            "step_samples": 120,
        },
    )
    assert r_builtin_pair.status_code == 200
    cache_entries = client.get("/api/cache").json()
    builtin_entries = [
        e for e in cache_entries if e["params"].get("episode_id") == "storm_20261004_05"
    ]
    custom_entries = [
        e for e in cache_entries if e["params"].get("episode_id") == "custom_e2e_nov"
    ]
    assert builtin_entries and all(
        "episode_sha256" not in e["params"].get("qc_params", {}) for e in builtin_entries
    )
    assert custom_entries and all(
        "episode_sha256" in e["params"].get("qc_params", {}) for e in custom_entries
    )

    # 6) Duplicate without overwrite -> 409; overwrite invalidates cache & changes WTC cache_key
    r_dup = client.post(
        "/api/episodes/import",
        data={"episode_id": "custom_e2e_nov", "label": "Dup", "overwrite": "false"},
        files=[("min_files", (min_files_v1[0].name, min_files_v1[0].read_bytes(), "text/plain"))],
    )
    assert r_dup.status_code == 409

    inputs_v2 = _create_synthetic_inputs(tmp_path / "v2", x_offset=65.0)
    min_files_v2 = sorted(inputs_v2["min_dir"].glob("*.min"))
    upload_files_v2 = [
        ("min_files", (p.name, p.read_bytes(), "text/plain")) for p in min_files_v2
    ] + [
        (
            "omni_files",
            (inputs_v2["omni_asc"].name, inputs_v2["omni_asc"].read_bytes(), "text/plain"),
        )
    ]
    r_ow = client.post(
        "/api/episodes/import",
        data={"episode_id": "custom_e2e_nov", "label": "E2E Nov v2", "overwrite": "true"},
        files=upload_files_v2,
    )
    assert r_ow.status_code == 200, r_ow.text
    assert r_ow.json()["episode"]["label"] == "E2E Nov v2"

    r_pair_after_ow = client.post("/api/cross/welch/pair", json=pair_req)
    assert r_pair_after_ow.status_code == 200
    assert r_pair_after_ow.json()["cache_hits"] == {"ST1": False, "TST": False}

    r_wtc2 = client.post("/api/jobs/wtc", json=wtc_req)
    assert r_wtc2.status_code == 200, r_wtc2.text
    job2 = r_wtc2.json()
    assert job2["cache_hit"] is False
    assert job2["cache_key"] != wtc_cache_key_v1

    with client.websocket_connect(f"/ws/jobs/{job2['job_id']}") as ws:
        while True:
            msg = ws.receive_json()
            if msg["status"] in ("completed", "cached", "failed", "cancelled"):
                assert msg["status"] == "completed"
                break

    # 7) Delete guards: built-in -> 403, missing -> 404, active job -> 409
    assert client.delete("/api/episodes/storm_20261009_11").status_code == 403
    assert client.delete("/api/episodes/nonexistent_ep").status_code == 404

    cm = CacheManager(
        user_cache_dir=settings.user_cache_dir,
        runtime_db_path=settings.runtime_db_path,
    )
    now = utc_now_iso()
    conn = cm.connect_runtime()
    try:
        conn.execute(
            """
            INSERT INTO jobs (
                job_id, job_type, cache_key, status, stage, progress_pct,
                completed_steps, total_steps, eta_sec, cache_hit, result_path,
                error_message, params_json, created_at, updated_at
            ) VALUES (
                'active-custom-job', 'cross_wtc', ?, 'running', 'mc', 10.0, 1, 10,
                5.0, 0, NULL, NULL, ?, ?, ?
            )
            """,
            ("a" * 64, json.dumps({"episode_id": "custom_e2e_nov"}), now, now),
        )
        conn.commit()
    finally:
        conn.close()

    assert client.delete("/api/episodes/custom_e2e_nov").status_code == 409
    assert (
        client.post(
            "/api/episodes/import",
            data={"episode_id": "custom_e2e_nov", "label": "Blocked", "overwrite": "true"},
            files=[
                ("min_files", (min_files_v2[0].name, min_files_v2[0].read_bytes(), "text/plain"))
            ],
        ).status_code
        == 409
    )

    conn2 = cm.connect_runtime()
    try:
        conn2.execute(
            "UPDATE jobs SET status = 'completed', stage = 'completed' "
            "WHERE job_id = 'active-custom-job'"
        )
        conn2.commit()
    finally:
        conn2.close()

    # 8) Delete custom episode -> clears directory, invalidates cache, catalog back to 4 / 50
    r_del = client.delete("/api/episodes/custom_e2e_nov")
    assert r_del.status_code == 200, r_del.text
    del_body = r_del.json()
    assert del_body["episode_id"] == "custom_e2e_nov"
    assert del_body["deleted"] is True
    assert del_body["invalidated_cache_entries"] >= 3  # 2 Phase 1 + 1 WTC

    assert not (settings.custom_episodes_dir / "custom_e2e_nov").exists()
    remaining_custom_cache = [
        e
        for e in client.get("/api/cache").json()
        if e["params"].get("episode_id") == "custom_e2e_nov"
    ]
    assert remaining_custom_cache == []

    cat_after = client.get("/api/catalog").json()
    assert len(cat_after["episodes"]) == 4
    assert len(cat_after["stations"]) == 50


def test_import_multipart_exceeds_default_1000_fields_limit(make_test_client, tmp_path: Path):
    client, _ = make_test_client()
    p = _write_iaga_day(
        tmp_path / "st120251110pmin.min",
        iaga_code="ST1",
        date_str="2025-11-10",
    )
    # 1010 extra multipart form parts (> Starlette default max_fields=1000, < max_fields=2500)
    parts: list[tuple[str, tuple[str | None, bytes] | tuple[str, bytes, str]]] = [
        ("episode_id", (None, b"custom_many_fields")),
        ("label", (None, b"Many Fields")),
        ("min_files", (p.name, p.read_bytes(), "text/plain")),
    ]
    for idx in range(1010):
        parts.append((f"extra_{idx}", (None, b"1")))

    resp = client.post("/api/episodes/import", files=parts)
    assert resp.status_code == 200, resp.text
    assert resp.json()["episode"]["episode_id"] == "custom_many_fields"

