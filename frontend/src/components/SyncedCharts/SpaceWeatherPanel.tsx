import React, { useCallback, useMemo } from "react";
import type * as echarts from "echarts";
import { AlertCircle, Sun } from "lucide-react";
import { useAnalysis } from "../../store/AnalysisContext";
import { useCursor } from "../../store/CursorContext";
import {
  buildExportFilename,
  formatCsvWithMetadata,
  renderEChartsToSvg,
} from "../../utils/exportUtils";
import { formatSolar1TimeFrame, formatUtcFull } from "../../utils/formatters";
import { ExportToolbar } from "../Common/ExportToolbar";
import { CursorOverlayLine } from "./CursorOverlayLine";
import {
  CHART_GRID_LEFT,
  CHART_GRID_RIGHT,
  useSyncedEChart,
} from "./useSyncedEChart";

export const SpaceWeatherPanel: React.FC = () => {
  const {
    state,
    dispatch,
    rawSpaceWeather,
    shiftedSolar1,
    episodeBoundsMs,
    loadingTimeseries,
  } = useAnalysis();
  const { setCursorUtcMs } = useCursor();

  const solar1Available = Boolean(
    rawSpaceWeather && rawSpaceWeather.solar1.available !== false && shiftedSolar1,
  );
  const omniAvailable = Boolean(rawSpaceWeather?.omni?.available);
  const ouluAvailable = Boolean(rawSpaceWeather?.oulu?.available);
  const anyAvailable = solar1Available || omniAvailable || ouluAvailable;
  const usingOmniImfFallback = !solar1Available && omniAvailable;

  const option = useMemo<echarts.EChartsCoreOption | null>(() => {
    if (!rawSpaceWeather || !anyAvailable) return null;

    const zipPair = (arr: (number | null)[] | undefined, tArr: number[]) => {
      if (!arr || tArr.length === 0) return [];
      const out: [number, number | null][] = new Array(tArr.length);
      for (let i = 0; i < tArr.length; i++) {
        out[i] = [tArr[i], arr[i] ?? null];
      }
      return out;
    };

    const s1 = shiftedSolar1?.solar1 ?? rawSpaceWeather.solar1;
    const s1TsMs = solar1Available ? s1.timestamps_utc.map((t) => Date.parse(t)) : [];
    const omniTsMs =
      omniAvailable && rawSpaceWeather.omni
        ? rawSpaceWeather.omni.timestamps_utc.map((t) => Date.parse(t))
        : [];
    const ouluTsMs =
      ouluAvailable && rawSpaceWeather.oulu
        ? rawSpaceWeather.oulu.timestamps_utc.map((t) => Date.parse(t))
        : [];

    const baseTsMs =
      s1TsMs.length > 0
        ? s1TsMs
        : omniTsMs.length > 0
          ? omniTsMs
          : ouluTsMs.length > 0
            ? ouluTsMs
            : rawSpaceWeather.solar1.timestamps_utc.map((t) => Date.parse(t));

    let bzData: [number, number | null][] = [];
    let bMagData: [number, number | null][] = [];
    let vswData: [number, number | null][] = [];
    let pdynData: [number, number | null][] = [];
    let bzName = "Bz GSM";
    let bMagName = "|B| GSM";
    let vswName = "|Vx|";
    let pdynName = "Pdyn";

    if (solar1Available && shiftedSolar1) {
      bzData = zipPair(s1.series.bz_gsm_nT, s1TsMs);
      bMagData = zipPair(s1.series.b_mag_gsm_nT, s1TsMs);
      vswData = s1TsMs.map((t, i): [number, number | null] => {
        const vx = s1.series.vx_gse_kms?.[i];
        return [t, vx !== null && vx !== undefined ? Math.abs(vx) : null];
      });
      pdynData = zipPair(s1.series.pdyn_nPa, s1TsMs);
    } else if (omniAvailable && rawSpaceWeather.omni) {
      const omSeries = rawSpaceWeather.omni.series;
      bzName = "OMNI Bz GSM";
      bMagName = "OMNI |B|";
      vswName = "OMNI Vsw";
      pdynName = "OMNI Pdyn";
      bzData = zipPair(omSeries.bz_gsm_nT, omniTsMs);
      bMagData = zipPair(omSeries.b_mag_nT ?? omSeries.b_mag_gsm_nT, omniTsMs);
      vswData = omniTsMs.map((t, i): [number, number | null] => {
        const fs = omSeries.flow_speed_kms?.[i];
        if (fs !== null && fs !== undefined) {
          return [t, fs];
        }
        const vx = omSeries.vx_gse_kms?.[i];
        return [t, vx !== null && vx !== undefined ? Math.abs(vx) : null];
      });
      pdynData = zipPair(omSeries.pdyn_nPa, omniTsMs);
    }

    const aeData =
      omniAvailable && rawSpaceWeather.omni
        ? zipPair(rawSpaceWeather.omni.series.ae_nT, omniTsMs)
        : [];
    const alData =
      omniAvailable && rawSpaceWeather.omni
        ? zipPair(rawSpaceWeather.omni.series.al_nT, omniTsMs)
        : [];
    const auData =
      omniAvailable && rawSpaceWeather.omni
        ? zipPair(rawSpaceWeather.omni.series.au_nT, omniTsMs)
        : [];

    const ouluDeltaData =
      ouluAvailable && rawSpaceWeather.oulu
        ? zipPair(rawSpaceWeather.oulu.delta_n_pct, ouluTsMs)
        : [];

    const xMin = episodeBoundsMs?.[0] ?? baseTsMs[0];
    const xMax = episodeBoundsMs?.[1] ?? baseTsMs[baseTsMs.length - 1];
    if (!Number.isFinite(xMin) || !Number.isFinite(xMax)) return null;

    return {
      animation: false,
      useUTC: true,
      backgroundColor: "transparent",
      tooltip: {
        trigger: "axis",
        axisPointer: { type: "line", link: [{ xAxisIndex: "all" }] },
        backgroundColor: "rgba(15, 23, 42, 0.94)",
        borderColor: "#334155",
        textStyle: { color: "#f1f5f9", fontSize: 11 },
        formatter: (params: unknown) => {
          const items = Array.isArray(params) ? params : [params];
          const first = items[0] as { axisValue?: number } | undefined;
          const header = first?.axisValue ? formatUtcFull(first.axisValue) : "";
          const lines = items.map((it) => {
            const p = it as { seriesName: string; marker: string; value: [number, number | null] };
            const v = p.value?.[1];
            return `${p.marker} ${p.seriesName}: <b>${typeof v === "number" ? v.toFixed(2) : "—"}</b>`;
          });
          return `<div class="mono">${header}<br/>${lines.join("<br/>")}</div>`;
        },
      },
      legend: {
        top: 2,
        left: CHART_GRID_LEFT,
        right: CHART_GRID_RIGHT,
        itemWidth: 12,
        itemHeight: 6,
        itemGap: 10,
        textStyle: { color: "#94a3b8", fontSize: 10 },
      },
      axisPointer: { link: [{ xAxisIndex: "all" }] },
      dataZoom: [
        {
          type: "inside",
          xAxisIndex: [0, 1, 2],
          filterMode: "none",
          zoomOnMouseWheel: true,
          moveOnMouseMove: true,
        },
      ],
      grid: [
        { left: CHART_GRID_LEFT, right: CHART_GRID_RIGHT, top: "12%", height: "22%", containLabel: false },
        { left: CHART_GRID_LEFT, right: CHART_GRID_RIGHT, top: "42%", height: "22%", containLabel: false },
        { left: CHART_GRID_LEFT, right: CHART_GRID_RIGHT, top: "72%", height: "21%", containLabel: false },
      ],
      xAxis: [
        {
          type: "time",
          gridIndex: 0,
          min: xMin,
          max: xMax,
          axisLabel: { show: false },
          axisLine: { lineStyle: { color: "#334155" } },
          splitLine: { lineStyle: { color: "rgba(51,65,85,0.28)" } },
        },
        {
          type: "time",
          gridIndex: 1,
          min: xMin,
          max: xMax,
          axisLabel: { show: false },
          axisLine: { lineStyle: { color: "#334155" } },
          splitLine: { lineStyle: { color: "rgba(51,65,85,0.28)" } },
        },
        {
          type: "time",
          gridIndex: 2,
          min: xMin,
          max: xMax,
          axisLabel: { color: "#94a3b8", fontSize: 10 },
          axisLine: { lineStyle: { color: "#334155" } },
          splitLine: { lineStyle: { color: "rgba(51,65,85,0.28)" } },
        },
      ],
      yAxis: [
        {
          type: "value",
          gridIndex: 0,
          name: "B [nT]",
          nameTextStyle: { color: "#94a3b8", fontSize: 10 },
          axisLabel: { color: "#94a3b8", fontSize: 10 },
          splitLine: { lineStyle: { color: "rgba(51,65,85,0.3)" } },
        },
        {
          type: "value",
          gridIndex: 1,
          name: "Vsw [km/s]",
          nameTextStyle: { color: "#0ea5e9", fontSize: 10 },
          axisLabel: { color: "#0ea5e9", fontSize: 10 },
          splitLine: { lineStyle: { color: "rgba(51,65,85,0.3)" } },
        },
        {
          type: "value",
          gridIndex: 1,
          position: "right",
          name: "Pdyn [nPa]",
          nameTextStyle: { color: "#f59e0b", fontSize: 10 },
          axisLabel: { color: "#f59e0b", fontSize: 10 },
          splitLine: { show: false },
        },
        {
          type: "value",
          gridIndex: 2,
          name: "AE [nT]",
          nameTextStyle: { color: "#fb7185", fontSize: 10 },
          axisLabel: { color: "#fb7185", fontSize: 10 },
          splitLine: { lineStyle: { color: "rgba(51,65,85,0.3)" } },
        },
        {
          type: "value",
          gridIndex: 2,
          position: "right",
          name: "ΔN/N0 [%]",
          nameTextStyle: { color: "#2dd4bf", fontSize: 10 },
          axisLabel: { color: "#2dd4bf", fontSize: 10 },
          splitLine: { show: false },
        },
      ],
      series: [
        {
          name: bzName,
          type: "line",
          xAxisIndex: 0,
          yAxisIndex: 0,
          showSymbol: false,
          lineStyle: { width: 1.4, color: "#f43f5e" },
          itemStyle: { color: "#f43f5e" },
          data: bzData,
          ...(solar1Available || omniAvailable
            ? {
                markLine: {
                  silent: true,
                  symbol: "none",
                  lineStyle: { color: "rgba(148,163,184,0.45)", type: "dashed" },
                  data: [{ yAxis: 0 }],
                },
              }
            : {}),
        },
        {
          name: bMagName,
          type: "line",
          xAxisIndex: 0,
          yAxisIndex: 0,
          showSymbol: false,
          lineStyle: { width: 1.1, color: "#94a3b8" },
          itemStyle: { color: "#94a3b8" },
          data: bMagData,
        },
        {
          name: vswName,
          type: "line",
          xAxisIndex: 1,
          yAxisIndex: 1,
          showSymbol: false,
          lineStyle: { width: 1.4, color: "#0ea5e9" },
          itemStyle: { color: "#0ea5e9" },
          data: vswData,
        },
        {
          name: pdynName,
          type: "line",
          xAxisIndex: 1,
          yAxisIndex: 2,
          showSymbol: false,
          lineStyle: { width: 1.3, color: "#f59e0b" },
          itemStyle: { color: "#f59e0b" },
          data: pdynData,
        },
        {
          name: "OMNI AE",
          type: "line",
          xAxisIndex: 2,
          yAxisIndex: 3,
          showSymbol: false,
          lineStyle: { width: 1.3, color: "#fb7185" },
          itemStyle: { color: "#fb7185" },
          data: aeData,
        },
        {
          name: "OMNI AU",
          type: "line",
          xAxisIndex: 2,
          yAxisIndex: 3,
          showSymbol: false,
          lineStyle: { width: 1.0, color: "#fda4af", type: "dashed" },
          itemStyle: { color: "#fda4af" },
          data: auData,
        },
        {
          name: "OMNI AL",
          type: "line",
          xAxisIndex: 2,
          yAxisIndex: 3,
          showSymbol: false,
          lineStyle: { width: 1.0, color: "#e11d48", type: "dotted" },
          itemStyle: { color: "#e11d48" },
          data: alData,
        },
        {
          name: "OULU ΔN/N0",
          type: "line",
          xAxisIndex: 2,
          yAxisIndex: 4,
          showSymbol: false,
          lineStyle: { width: 1.4, color: "#2dd4bf" },
          itemStyle: { color: "#2dd4bf" },
          data: ouluDeltaData,
        },
      ],
    };
  }, [
    rawSpaceWeather,
    shiftedSolar1,
    solar1Available,
    omniAvailable,
    ouluAvailable,
    anyAvailable,
    episodeBoundsMs,
  ]);

  const { containerRef } = useSyncedEChart({
    option,
    viewRangeMs: state.viewRangeMs,
    boundsMs: episodeBoundsMs,
    onViewRangeChange: (rangeMs) =>
      dispatch({ type: "SET_VIEW_RANGE", rangeMs, boundsMs: episodeBoundsMs }),
    onCursorChange: setCursorUtcMs,
  });

  const exportBase = buildExportFilename(
    [
      "space_weather",
      state.episodeId,
      solar1Available ? state.solar1ShiftMode : omniAvailable ? "omni_bsn" : "oulu_only",
    ],
    "svg",
  ).replace(/\.svg$/, "");

  const getExportSvg = useCallback(() => {
    if (!option) return null;
    const sources: string[] = [];
    if (solar1Available) sources.push(`SOLAR-1 (${state.solar1ShiftMode})`);
    if (omniAvailable) sources.push("OMNI");
    if (ouluAvailable) sources.push("OULU NM");
    return renderEChartsToSvg(option, {
      width: 920,
      height: 360,
      theme: state.exportTheme,
      viewRangeMs: state.viewRangeMs,
      title: `Space Weather (${state.episodeId})`,
      desc: sources.join(", ") || "Space Weather",
    });
  }, [
    option,
    solar1Available,
    omniAvailable,
    ouluAvailable,
    state.exportTheme,
    state.viewRangeMs,
    state.episodeId,
    state.solar1ShiftMode,
  ]);

  const getExportCsv = useCallback(() => {
    if (!rawSpaceWeather || !anyAvailable) return null;
    const omniMap = new Map<string, number>();
    if (omniAvailable && rawSpaceWeather.omni) {
      rawSpaceWeather.omni.timestamps_utc.forEach((t, idx) => omniMap.set(t, idx));
    }
    const ouluMap = new Map<string, number>();
    if (ouluAvailable && rawSpaceWeather.oulu) {
      rawSpaceWeather.oulu.timestamps_utc.forEach((t, idx) => ouluMap.set(t, idx));
    }

    if (solar1Available && shiftedSolar1) {
      const s1 = shiftedSolar1.solar1;
      const rows = s1.timestamps_utc.map((t, i) => {
        const oi = omniMap.get(t);
        const nmi = ouluMap.get(t);
        return [
          t,
          s1.series.bz_gsm_nT?.[i] ?? null,
          s1.series.b_mag_gsm_nT?.[i] ?? null,
          s1.series.vx_gse_kms?.[i] ?? null,
          s1.series.pdyn_nPa?.[i] ?? null,
          s1.propagation_delay_min[i] ?? null,
          oi !== undefined ? (rawSpaceWeather.omni?.series.ae_nT?.[oi] ?? null) : null,
          oi !== undefined ? (rawSpaceWeather.omni?.series.au_nT?.[oi] ?? null) : null,
          oi !== undefined ? (rawSpaceWeather.omni?.series.al_nT?.[oi] ?? null) : null,
          nmi !== undefined ? (rawSpaceWeather.oulu?.delta_n_pct?.[nmi] ?? null) : null,
        ];
      });
      return formatCsvWithMetadata(
        {
          episode_id: state.episodeId,
          solar1_available: true,
          solar1_time_frame: s1.time_frame,
          solar1_shift_mode: state.solar1ShiftMode,
          ref_distance_km: s1.ref_distance_km,
          manual_lag_min: state.solar1ShiftMode === "manual" ? state.manualLagMin : "",
          omni_available: omniAvailable,
          oulu_available: ouluAvailable,
          oulu_baseline_cpm: rawSpaceWeather.oulu?.baseline_cpm ?? "",
        },
        [
          "timestamp_utc",
          "bz_gsm_nT",
          "b_mag_gsm_nT",
          "vx_gse_kms",
          "pdyn_nPa",
          "solar1_delay_min",
          "omni_ae_nT",
          "omni_au_nT",
          "omni_al_nT",
          "oulu_delta_n_pct",
        ],
        rows,
      );
    }

    const baseTimestamps =
      omniAvailable && rawSpaceWeather.omni && rawSpaceWeather.omni.timestamps_utc.length > 0
        ? rawSpaceWeather.omni.timestamps_utc
        : ouluAvailable && rawSpaceWeather.oulu && rawSpaceWeather.oulu.timestamps_utc.length > 0
          ? rawSpaceWeather.oulu.timestamps_utc
          : rawSpaceWeather.solar1.timestamps_utc;

    const rows = baseTimestamps.map((t) => {
      const oi = omniMap.get(t);
      const nmi = ouluMap.get(t);
      const omSeries = rawSpaceWeather.omni?.series;
      const fs = oi !== undefined ? omSeries?.flow_speed_kms?.[oi] : undefined;
      const vx = oi !== undefined ? omSeries?.vx_gse_kms?.[oi] : undefined;
      const vsw =
        fs !== null && fs !== undefined
          ? fs
          : vx !== null && vx !== undefined
            ? Math.abs(vx)
            : null;
      return [
        t,
        oi !== undefined ? (omSeries?.bz_gsm_nT?.[oi] ?? null) : null,
        oi !== undefined ? (omSeries?.b_mag_nT?.[oi] ?? omSeries?.b_mag_gsm_nT?.[oi] ?? null) : null,
        vsw,
        oi !== undefined ? (omSeries?.pdyn_nPa?.[oi] ?? null) : null,
        oi !== undefined ? (omSeries?.ae_nT?.[oi] ?? null) : null,
        oi !== undefined ? (omSeries?.au_nT?.[oi] ?? null) : null,
        oi !== undefined ? (omSeries?.al_nT?.[oi] ?? null) : null,
        nmi !== undefined ? (rawSpaceWeather.oulu?.delta_n_pct?.[nmi] ?? null) : null,
      ];
    });
    return formatCsvWithMetadata(
      {
        episode_id: state.episodeId,
        solar1_available: false,
        imf_plasma_source: omniAvailable ? "OMNI (BSN)" : "none",
        omni_available: omniAvailable,
        oulu_available: ouluAvailable,
        oulu_baseline_cpm: rawSpaceWeather.oulu?.baseline_cpm ?? "",
      },
      [
        "timestamp_utc",
        "omni_bz_gsm_nT",
        "omni_b_mag_nT",
        "omni_vsw_kms",
        "omni_pdyn_nPa",
        "omni_ae_nT",
        "omni_au_nT",
        "omni_al_nT",
        "oulu_delta_n_pct",
      ],
      rows,
    );
  }, [
    rawSpaceWeather,
    shiftedSolar1,
    solar1Available,
    omniAvailable,
    ouluAvailable,
    anyAvailable,
    state.episodeId,
    state.solar1ShiftMode,
    state.manualLagMin,
  ]);

  return (
    <section className="panel-card deck-panel">
      <div className="panel-header">
        <div className="panel-title-group">
          <Sun size={15} color="#f59e0b" />
          <span>Space Weather: SOLAR-1 · OMNI · OULU NM</span>
          {solar1Available && shiftedSolar1 ? (
            <span className="pill pill-accent mono">
              {formatSolar1TimeFrame(state.solar1ShiftMode, shiftedSolar1.meanDelayMin)}
            </span>
          ) : usingOmniImfFallback ? (
            <span className="pill pill-warn mono" data-testid="sw-solar1-fallback-badge">
              SOLAR-1 unavailable · OMNI (BSN)
            </span>
          ) : rawSpaceWeather ? (
            <span className="pill pill-warn" data-testid="sw-solar1-unavailable-badge">
              SOLAR-1 unavailable
            </span>
          ) : null}
        </div>
        <div className="panel-controls">
          {rawSpaceWeather?.omni && !omniAvailable && (
            <span className="pill pill-warn">
              <AlertCircle size={12} />
              <span>OMNI unavailable for this episode</span>
            </span>
          )}
          {rawSpaceWeather?.oulu && !ouluAvailable && (
            <span className="pill pill-warn" data-testid="sw-oulu-unavailable-badge">
              <AlertCircle size={12} />
              <span>OULU unavailable</span>
            </span>
          )}
          {loadingTimeseries && <span className="pill">Loading…</span>}
          <ExportToolbar
            baseFilename={exportBase}
            getSvg={getExportSvg}
            svgWidth={920}
            svgHeight={360}
            getCsv={getExportCsv}
            disabled={!option}
          />
        </div>
      </div>
      <div className="panel-body">
        {rawSpaceWeather && !anyAvailable ? (
          <div className="empty-note sw-empty-state" data-testid="sw-empty-state">
            <AlertCircle size={18} color="var(--warn)" />
            <div>
              <strong>Space weather auxiliary streams unavailable</strong>
            </div>
            <div className="hint-text">
              No SOLAR-1, OMNI, or OULU NM data were imported for this episode. Magnetometer
              analysis remains fully available on the other tabs.
            </div>
          </div>
        ) : (
          <div className="chart-fill-wrap">
            <div ref={containerRef} className="chart-host" />
            <CursorOverlayLine viewRangeMs={state.viewRangeMs} top="12%" bottom="7%" />
          </div>
        )}
      </div>
    </section>
  );
};
