import { act } from "react";
import { createRoot, type Root } from "react-dom/client";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type {
  CatalogResponse,
  EpisodeInfo,
  ImportEpisodeResponse,
  SpaceWeatherResponse,
  StationInfo,
} from "../../api/types";
import { AnalysisContext, type AnalysisContextValue } from "../../store/AnalysisContext";
import {
  INITIAL_ANALYSIS_STATE,
  resolveStationsForCatalog,
  selectEpisodeFromCatalog,
} from "../../store/analysisReducer";
import { applySolar1Shift } from "../../utils/ballisticShift";
import * as exportUtils from "../../utils/exportUtils";
import { MAP_REGION_PRESETS } from "../../utils/mapProjection";
import { ALL_49_STATIONS } from "../../utils/__tests__/fixtures/stations49";
import { ControlSidebar } from "../Layout/ControlSidebar";
import { ImportEpisodeModal } from "../Layout/ImportEpisodeModal";
import { StationMapPanel } from "../StationMap/StationMapPanel";
import { SpaceWeatherPanel } from "../SyncedCharts/SpaceWeatherPanel";

interface MockChartRecord {
  el: HTMLElement;
  disposed: boolean;
  setOptionCalls: number;
  lastOption: unknown;
}

const mockCharts: MockChartRecord[] = [];

vi.mock("echarts", () => {
  return {
    init: vi.fn((el: HTMLElement) => {
      const rec: MockChartRecord = {
        el,
        disposed: false,
        setOptionCalls: 0,
        lastOption: null,
      };
      mockCharts.push(rec);
      return {
        group: "",
        setOption: vi.fn((opt: unknown) => {
          rec.setOptionCalls += 1;
          rec.lastOption = opt;
        }),
        dispatchAction: vi.fn(),
        getOption: vi.fn(() => ({ dataZoom: [{ startValue: 0, endValue: 1 }] })),
        resize: vi.fn(),
        on: vi.fn(),
        off: vi.fn(),
        dispose: vi.fn(() => {
          rec.disposed = true;
        }),
      };
    }),
    connect: vi.fn(),
  };
});

function makeContext(overrides: Partial<AnalysisContextValue> = {}): AnalysisContextValue {
  return {
    state: {
      ...INITIAL_ANALYSIS_STATE,
      episodeId: "custom_20251110_14",
      viewRangeMs: [Date.UTC(2025, 10, 10, 0, 0), Date.UTC(2025, 10, 14, 23, 59)],
      cursorUtcMs: Date.UTC(2025, 10, 11, 12, 0),
    },
    dispatch: vi.fn(),
    health: null,
    catalog: null,
    activeEpisode: null,
    episodeBoundsMs: [Date.UTC(2025, 10, 10, 0, 0), Date.UTC(2025, 10, 14, 23, 59)],
    stationMetaMap: new Map(),
    stationAvailabilityMap: new Map(),
    geomag: null,
    rawSpaceWeather: null,
    shiftedSolar1: null,
    polarizationRaw: null,
    maskedPolarization: null,
    welchPairRaw: null,
    welchPairSig: null,
    maskedWelch: null,
    flrProfile: null,
    wtcResult: null,
    loadingCatalog: false,
    loadingTimeseries: false,
    loadingPolarization: false,
    loadingWelch: false,
    loadingFlr: false,
    loadingWtcResult: false,
    globalError: null,
    polarizationError: null,
    welchError: null,
    flrError: null,
    wtcError: null,
    baselineWarning: null,
    refreshJobsAndCache: vi.fn().mockResolvedValue(undefined),
    refreshCatalog: vi.fn().mockResolvedValue(undefined),
    removeCustomEpisode: vi.fn().mockResolvedValue(undefined),
    launchWtcJob: vi.fn().mockResolvedValue(null),
    cancelWtcJob: vi.fn().mockResolvedValue(undefined),
    openWtcJobResult: vi.fn().mockResolvedValue(undefined),
    loadFlrAtCursor: vi.fn().mockResolvedValue(undefined),
    triggerShutdown: vi.fn().mockResolvedValue(undefined),
    ...overrides,
  };
}

function setInputFiles(input: HTMLInputElement, files: File[]) {
  Object.defineProperty(input, "files", {
    value: files,
    configurable: true,
  });
  input.dispatchEvent(new Event("change", { bubbles: true }));
}

function setTextInput(input: HTMLInputElement, value: string) {
  const setter = Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, "value")?.set;
  setter?.call(input, value);
  input.dispatchEvent(new Event("input", { bubbles: true }));
  input.dispatchEvent(new Event("change", { bubbles: true }));
}

describe("Stage 3: Optional space weather, dynamic regions, and offline episode import", () => {
  let host: HTMLDivElement;
  let root: Root;

  beforeEach(() => {
    (globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
    class MockRO {
      observe() {}
      disconnect() {}
      unobserve() {}
    }
    (globalThis as unknown as { ResizeObserver: unknown }).ResizeObserver = MockRO;
    mockCharts.length = 0;
    host = document.createElement("div");
    document.body.appendChild(host);
    root = createRoot(host);
  });

  afterEach(() => {
    act(() => {
      root.unmount();
    });
    host.remove();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it("renders SpaceWeatherPanel with OMNI fallback and resilient CSV export when SOLAR-1 and OULU are unavailable", () => {
    const ts = ["2025-11-11T00:00:00Z", "2025-11-11T00:01:00Z"];
    const sw: SpaceWeatherResponse = {
      episode_id: "custom_20251110_14",
      solar1: {
        available: false,
        timestamps_utc: ts,
        time_frame: "L1",
        shift_mode: "l1_raw",
        ref_distance_km: 1_400_000,
        propagation_delay_min: [null, null],
        series: {},
        swips_flags: [null, null],
        is_swips_valid: [false, false],
        warning: "SOLAR-1 L1 data are not available for custom_20251110_14.",
      },
      omni: {
        available: true,
        time_frame: "BSN",
        timestamps_utc: ts,
        series: {
          bz_gsm_nT: [-12.5, -14.0],
          b_mag_nT: [22.0, 24.5],
          flow_speed_kms: [620.0, 640.0],
          pdyn_nPa: [6.4, 7.1],
          ae_nT: [450.0, 510.0],
          au_nT: [150.0, 170.0],
          al_nT: [-300.0, -340.0],
        },
        warning: null,
      },
      oulu: {
        available: false,
        timestamps_utc: ts,
        baseline_cpm: null,
        corrected_cpm: [null, null],
        uncorrected_cpm: [null, null],
        pressure_mbar: [null, null],
        delta_n_pct: [null, null],
        warning: "OULU NM data are not available for custom_20251110_14.",
      },
    };

    const dlSpy = vi.spyOn(exportUtils, "downloadTextFile").mockImplementation(() => {});
    const ctx = makeContext({
      rawSpaceWeather: sw,
      shiftedSolar1: {
        solar1: sw.solar1,
        meanDelayMin: 0,
        minDelayMin: 0,
        maxDelayMin: 0,
      },
    });

    act(() => {
      root.render(
        <AnalysisContext.Provider value={ctx}>
          <SpaceWeatherPanel />
        </AnalysisContext.Provider>,
      );
    });

    expect(host.querySelector('[data-testid="sw-solar1-fallback-badge"]')?.textContent).toContain(
      "SOLAR-1 unavailable · OMNI (BSN)",
    );
    expect(host.querySelector('[data-testid="sw-oulu-unavailable-badge"]')?.textContent).toContain(
      "OULU unavailable",
    );
    expect(mockCharts).toHaveLength(1);
    const opt = mockCharts[0].lastOption as {
      series: Array<{ name: string; data: Array<[number, number | null]> }>;
    };
    const names = opt.series.map((s) => s.name);
    expect(names).toContain("OMNI Bz GSM");
    expect(names).toContain("OMNI |B|");
    expect(names).toContain("OMNI Vsw");
    expect(names).toContain("OMNI Pdyn");
    expect(names).toContain("OMNI AE");
    expect(opt.series.find((s) => s.name === "OMNI Bz GSM")?.data[0]?.[1]).toBe(-12.5);
    expect(opt.series.find((s) => s.name === "OMNI Vsw")?.data[0]?.[1]).toBe(620);

    const csvBtn = host.querySelector('button[title="Export CSV"]') as HTMLButtonElement;
    expect(csvBtn).not.toBeNull();
    expect(csvBtn.disabled).toBe(false);
    act(() => {
      csvBtn.click();
    });
    expect(dlSpy).toHaveBeenCalledTimes(1);
    const csvText = String(dlSpy.mock.calls[0][1]);
    expect(csvText).toContain("# solar1_available: false");
    expect(csvText).toContain("# imf_plasma_source: OMNI (BSN)");
    expect(csvText).toContain("omni_bz_gsm_nT,omni_b_mag_nT,omni_vsw_kms,omni_pdyn_nPa");
    expect(csvText).toContain("-12.5,22,620,6.4,450");
  });

  it("renders a clean offline empty-state without initializing ECharts when all 3 space weather sources are unavailable", () => {
    const ts = ["2025-11-11T00:00:00Z", "2025-11-11T00:01:00Z"];
    const sw: SpaceWeatherResponse = {
      episode_id: "custom_only_min",
      solar1: {
        available: false,
        timestamps_utc: ts,
        time_frame: "L1",
        shift_mode: "l1_raw",
        ref_distance_km: 1_400_000,
        propagation_delay_min: [null, null],
        series: {},
        swips_flags: [null, null],
        is_swips_valid: [false, false],
        warning: "SOLAR-1 unavailable",
      },
      omni: {
        available: false,
        time_frame: "BSN",
        timestamps_utc: ts,
        series: {},
        warning: "OMNI unavailable",
      },
      oulu: {
        available: false,
        timestamps_utc: ts,
        baseline_cpm: null,
        corrected_cpm: [null, null],
        uncorrected_cpm: [null, null],
        pressure_mbar: [null, null],
        delta_n_pct: [null, null],
        warning: "OULU unavailable",
      },
    };

    const ctx = makeContext({
      rawSpaceWeather: sw,
      shiftedSolar1: {
        solar1: sw.solar1,
        meanDelayMin: 0,
        minDelayMin: 0,
        maxDelayMin: 0,
      },
    });

    act(() => {
      root.render(
        <AnalysisContext.Provider value={ctx}>
          <SpaceWeatherPanel />
        </AnalysisContext.Provider>,
      );
    });

    expect(mockCharts).toHaveLength(0);
    const empty = host.querySelector('[data-testid="sw-empty-state"]');
    expect(empty).not.toBeNull();
    expect(empty?.textContent).toContain("Space weather auxiliary streams unavailable");
    expect((host.querySelector('button[title="Export CSV"]') as HTMLButtonElement).disabled).toBe(true);
    expect((host.querySelector('button[title="Export vector SVG"]') as HTMLButtonElement).disabled).toBe(true);
  });

  it("renders Other optgroup, disables SOLAR-1 shift when unavailable, and enforces Delete button only on custom episodes", async () => {
    const builtinEp: EpisodeInfo = {
      episode_id: "storm_20261009_11",
      label: "Oct 9-11, 2026",
      start_utc: "2026-10-09T00:00:00Z",
      end_utc: "2026-10-11T23:59:00Z",
      n_minutes: 4320,
      n_days: 3,
      omni_available: true,
      oulu_baseline_cpm: 6000,
      solar1_available: true,
      oulu_available: true,
      source: "builtin",
    };
    const customEp: EpisodeInfo = {
      episode_id: "custom_20251110_14",
      label: "Nov 2025 G4",
      start_utc: "2025-11-10T00:00:00Z",
      end_utc: "2025-11-14T23:59:00Z",
      n_minutes: 7200,
      n_days: 5,
      omni_available: true,
      oulu_baseline_cpm: null,
      solar1_available: false,
      oulu_available: false,
      source: "custom",
    };

    const stations: StationInfo[] = [
      {
        iaga_code: "LVV",
        station_name: "Lviv",
        station_type: "magnetometer",
        region: "Europe",
        lat_deg: 49.9,
        lon_deg: 23.75,
        elev_m: 400,
        orig_format: "XYZF",
        has_baseline: true,
        mean_vec_norm_nT: 49000,
        days_present: 3,
        source_of_data: "INTERMAGNET",
        cutoff_rigidity_gv: null,
        barometric_coeff: null,
      },
      {
        iaga_code: "OTT",
        station_name: "Ottawa",
        station_type: "magnetometer",
        region: "Canada",
        lat_deg: 45.4,
        lon_deg: -75.55,
        elev_m: 80,
        orig_format: "XYZF",
        has_baseline: true,
        mean_vec_norm_nT: 54000,
        days_present: 3,
        source_of_data: "INTERMAGNET",
        cutoff_rigidity_gv: null,
        barometric_coeff: null,
      },
      {
        iaga_code: "JIC",
        station_name: "Jicamarca",
        station_type: "magnetometer",
        region: "Other",
        lat_deg: -11.95,
        lon_deg: -76.87,
        elev_m: 500,
        orig_format: "XYZF",
        has_baseline: true,
        mean_vec_norm_nT: 25000,
        days_present: 5,
        source_of_data: "INTERMAGNET",
        cutoff_rigidity_gv: null,
        barometric_coeff: null,
      },
    ];
    const catalog: CatalogResponse = {
      episodes: [builtinEp, customEp],
      stations,
      availability: [],
      metadata: {},
    };
    const stationMetaMap = new Map(stations.map((s) => [s.iaga_code, s]));

    // 1. Built-in episode: no Delete button, SOLAR-1 shift enabled
    const builtinCtx = makeContext({
      catalog,
      stationMetaMap,
      activeEpisode: builtinEp,
      state: {
        ...INITIAL_ANALYSIS_STATE,
        episodeId: builtinEp.episode_id,
        stationA: "LVV",
        stationB: "JIC",
      },
    });
    act(() => {
      root.render(
        <AnalysisContext.Provider value={builtinCtx}>
          <ControlSidebar />
        </AnalysisContext.Provider>,
      );
    });

    expect(host.querySelector('[data-testid="open-import-episode-btn"]')).not.toBeNull();
    expect(host.querySelector('[data-testid="delete-custom-episode-btn"]')).toBeNull();
    const otherGroups = Array.from(host.querySelectorAll('optgroup[label="Other"]'));
    expect(otherGroups).toHaveLength(2);
    expect(otherGroups[0].textContent).toContain("JIC — Jicamarca");
    expect(otherGroups[1].textContent).toContain("JIC — Jicamarca");

    // 2. Custom episode without SOLAR-1: shift buttons disabled, Delete button present + confirmed
    const removeCustomEpisode = vi.fn().mockResolvedValue(undefined);
    const customCtx = makeContext({
      catalog,
      stationMetaMap,
      activeEpisode: customEp,
      removeCustomEpisode,
      rawSpaceWeather: {
        episode_id: customEp.episode_id,
        solar1: {
          available: false,
          timestamps_utc: ["2025-11-10T00:00:00Z"],
          time_frame: "L1",
          shift_mode: "l1_raw",
          ref_distance_km: 1_400_000,
          propagation_delay_min: [null],
          series: {},
          swips_flags: [null],
          is_swips_valid: [false],
          warning: "SOLAR-1 unavailable",
        },
        omni: null,
        oulu: null,
      },
      state: {
        ...INITIAL_ANALYSIS_STATE,
        episodeId: customEp.episode_id,
        stationA: "LVV",
        stationB: "JIC",
      },
    });

    act(() => {
      root.render(
        <AnalysisContext.Provider value={customCtx}>
          <ControlSidebar />
        </AnalysisContext.Provider>,
      );
    });

    expect(host.querySelector('[data-testid="solar1-unavailable-hint"]')?.textContent).toContain(
      "SOLAR-1 unavailable for this episode",
    );
    const shiftBtns = Array.from(host.querySelectorAll(".segmented button")).filter((b) =>
      ["Auto Vx", "L1 Raw", "Manual"].includes(b.textContent?.trim() ?? ""),
    ) as HTMLButtonElement[];
    expect(shiftBtns).toHaveLength(3);
    for (const btn of shiftBtns) {
      expect(btn.disabled).toBe(true);
    }

    const delBtn = host.querySelector('[data-testid="delete-custom-episode-btn"]') as HTMLButtonElement;
    expect(delBtn).not.toBeNull();
    act(() => {
      delBtn.click();
    });
    expect(host.querySelector('[data-testid="delete-episode-modal"]')).not.toBeNull();
    await act(async () => {
      (host.querySelector('[data-testid="confirm-delete-episode-btn"]') as HTMLButtonElement).click();
    });
    expect(removeCustomEpisode).toHaveBeenCalledWith("custom_20251110_14");
  });

  it("submits offline FormData in ImportEpisodeModal, displays QC summary, and opens imported episode", async () => {
    const refreshCatalog = vi.fn().mockResolvedValue(undefined);
    const onClose = vi.fn();
    let capturedUrl = "";
    let capturedInit: RequestInit | undefined;

    const mockResp: ImportEpisodeResponse = {
      episode: {
        episode_id: "custom_20251110_12",
        label: "Custom 2025-11-10 .. 2025-11-12",
        start_utc: "2025-11-10T00:00:00Z",
        end_utc: "2025-11-12T23:59:00Z",
        n_minutes: 4320,
        n_days: 3,
        omni_available: true,
        oulu_baseline_cpm: 6012.5,
        solar1_available: false,
        oulu_available: true,
        source: "custom",
      },
      stations_count: 2,
      files_parsed: 2,
      duplicates_resolved: 1,
      qc_summary: {
        qc_version: "1.0.0",
        despiked_points: 3,
        interpolated_points: 2,
        plateau_windows: 1,
        plateau_minutes: 15,
        flatline_windows: 1,
        flatline_minutes: 20,
        baseline_steps: 1,
      },
      warnings: ["Resolved 1 duplicate (d>q>p>v)."],
    };

    const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      capturedUrl = typeof input === "string" ? input : input.toString();
      capturedInit = init;
      return Promise.resolve(
        new Response(JSON.stringify(mockResp), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        }),
      );
    });
    vi.stubGlobal("fetch", fetchMock);

    const ctx = makeContext({ refreshCatalog });
    act(() => {
      root.render(
        <AnalysisContext.Provider value={ctx}>
          <ImportEpisodeModal isOpen onClose={onClose} />
        </AnalysisContext.Provider>,
      );
    });

    // Zero URL inputs or external HTTP links in the offline import modal
    expect(host.querySelector('input[type="url"]')).toBeNull();
    const modalHtmlNoSvgNs = host.innerHTML.replace(/http:\/\/www\.w3\.org\/2000\/svg/g, "");
    expect(modalHtmlNoSvgNs).not.toMatch(/https?:\/\//i);

    const minInput = host.querySelector('[data-testid="import-min-files-input"]') as HTMLInputElement;
    const omniInput = host.querySelector('[data-testid="import-omni-files-input"]') as HTMLInputElement;
    const ouluInput = host.querySelector('[data-testid="import-oulu-files-input"]') as HTMLInputElement;

    const minF1 = new File(["min-1"], "tst20251110dmin.min", { type: "text/plain" });
    const minF2 = new File(["min-2"], "tst20251112qmin.min", { type: "text/plain" });
    const omniF = new File(["omni"], "omni_202511.asc", { type: "text/plain" });
    const ouluF = new File(["oulu"], "oulu_202511.csv", { type: "text/csv" });

    act(() => {
      setInputFiles(minInput, [minF1, minF2]);
      setInputFiles(omniInput, [omniF]);
      setInputFiles(ouluInput, [ouluF]);
    });

    const idInput = host.querySelector('[data-testid="import-episode-id-input"]') as HTMLInputElement;
    const labelInput = host.querySelector('[data-testid="import-episode-label-input"]') as HTMLInputElement;
    expect(idInput.value).toBe("custom_20251110_12");
    expect(labelInput.value).toBe("Custom 2025-11-10 .. 2025-11-12");

    // Allow manual refinement of label while keeping valid episode_id
    act(() => {
      setTextInput(labelInput, "Nov 2025 Pilot");
    });

    await act(async () => {
      (host.querySelector('[data-testid="import-submit-btn"]') as HTMLButtonElement).click();
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(capturedUrl).toBe("/api/episodes/import");
    expect(capturedInit?.method).toBe("POST");
    expect(capturedInit?.body).toBeInstanceOf(FormData);
    const reqHeaders = new Headers(capturedInit?.headers);
    expect(reqHeaders.has("Content-Type")).toBe(false);

    const sentFd = capturedInit?.body as FormData;
    expect(sentFd.get("episode_id")).toBe("custom_20251110_12");
    expect(sentFd.get("label")).toBe("Nov 2025 Pilot");
    expect(sentFd.getAll("min_files")).toHaveLength(2);
    expect(sentFd.getAll("omni_files")).toHaveLength(1);
    expect(sentFd.getAll("oulu_files")).toHaveLength(1);

    const summary = host.querySelector('[data-testid="import-qc-summary"]');
    expect(summary).not.toBeNull();
    expect(summary?.textContent).toContain("2 files · 2 stations");
    expect(summary?.textContent).toContain("3 / 2 pts");
    expect(summary?.textContent).toContain("1 win (15m)");
    expect(summary?.textContent).toContain("1 win (20m)");
    expect(summary?.textContent).toContain("Resolved 1 duplicate (d>q>p>v).");

    await act(async () => {
      (host.querySelector('[data-testid="import-open-episode-btn"]') as HTMLButtonElement).click();
    });
    expect(refreshCatalog).toHaveBeenCalledWith("custom_20251110_12");
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("handles non-default catalogs, applySolar1Shift available=false guard, and dynamic StationMapPanel station counts", async () => {
    const customOnlyEps: EpisodeInfo[] = [
      {
        episode_id: "custom_20251110_14",
        label: "Nov 2025 G4",
        start_utc: "2025-11-10T00:00:00Z",
        end_utc: "2025-11-14T23:59:00Z",
        n_minutes: 7200,
        n_days: 5,
        omni_available: true,
        oulu_baseline_cpm: null,
        solar1_available: false,
        oulu_available: false,
        source: "custom",
      },
    ];
    expect(selectEpisodeFromCatalog([])).toBeNull();
    expect(selectEpisodeFromCatalog(customOnlyEps)?.episode_id).toBe("custom_20251110_14");

    const customMags: StationInfo[] = [
      {
        iaga_code: "TST",
        station_name: "Test Station",
        station_type: "magnetometer",
        region: "Other",
        lat_deg: 10,
        lon_deg: 20,
        elev_m: 100,
        orig_format: "XYZF",
        has_baseline: true,
        mean_vec_norm_nT: 40000,
        days_present: 5,
        source_of_data: "INTERMAGNET",
        cutoff_rigidity_gv: null,
        barometric_coeff: null,
      },
      {
        iaga_code: "JIC",
        station_name: "Jicamarca",
        station_type: "magnetometer",
        region: "Other",
        lat_deg: -11.95,
        lon_deg: -76.87,
        elev_m: 500,
        orig_format: "XYZF",
        has_baseline: true,
        mean_vec_norm_nT: 25000,
        days_present: 5,
        source_of_data: "INTERMAGNET",
        cutoff_rigidity_gv: null,
        barometric_coeff: null,
      },
    ];
    const resolved = resolveStationsForCatalog(
      { stations: customMags, availability: [] },
      "custom_20251110_14",
      "LVV",
      "BEL",
    );
    expect(resolved).toEqual({ stationA: "TST", stationB: "JIC", changed: true });

    const shiftSkipped = applySolar1Shift(
      {
        available: false,
        timestamps_utc: ["2025-11-10T00:00:00Z", "2025-11-10T00:01:00Z"],
        time_frame: "L1",
        shift_mode: "l1_raw",
        ref_distance_km: 1_400_000,
        propagation_delay_min: [null, null],
        series: {},
        swips_flags: [null, null],
        is_swips_valid: [false, false],
        warning: "SOLAR-1 unavailable",
      },
      "ballistic_auto",
    );
    expect(shiftSkipped.meanDelayMin).toBe(0);
    expect(shiftSkipped.solar1.available).toBe(false);

    // Preset labels contain no hardcoded 49/37/12
    for (const preset of Object.values(MAP_REGION_PRESETS)) {
      expect(preset.label).not.toMatch(/\b(49|37|12)\b/);
    }

    // StationMapPanel renders dynamic count when 51 magnetometers exist
    const stations51: StationInfo[] = [
      ...ALL_49_STATIONS.map((s) => ({
        iaga_code: s.iaga,
        station_name: s.iaga,
        station_type: "magnetometer",
        region: s.region,
        lat_deg: s.lat,
        lon_deg: s.lon,
        elev_m: 100,
        orig_format: "XYZF",
        has_baseline: s.hasBaseline,
        mean_vec_norm_nT: s.hasBaseline ? 48000 : 500,
        days_present: 5,
        source_of_data: "INTERMAGNET",
        cutoff_rigidity_gv: null,
        barometric_coeff: null,
      })),
      ...customMags,
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = typeof input === "string" ? input : input.toString();
        if (url.includes("/api/cross/welch/pair")) {
          return Promise.resolve(
            new Response(
              JSON.stringify({
                episode_id: "custom_20251110_14",
                station_i: "LVV",
                station_j: "BEL",
                component: "X",
                coord_frame: "XYZ",
                band: "Pc5",
                available: false,
                cache_hits: {},
                window_timestamps_utc: [],
                freqs_hz: [],
                K_ij: [],
                n_eff: [],
                gamma2: [],
                gamma2_crit: [],
                phase_deg: [],
                phase_deg_masked: [],
                is_significant: [],
                is_valid: [],
                gamma2_tf: [],
                gamma2_crit_tf: [],
                phase_deg_tf: [],
                phase_deg_tf_masked: [],
                azimuthal: null,
                warnings: [],
              }),
              { status: 200 },
            ),
          );
        }
        return Promise.resolve(
          new Response(
            JSON.stringify({
              episode_id: "custom_20251110_14",
              band: "Pc5",
              coord_frame: "XYZ",
              stations: [],
            }),
            { status: 200 },
          ),
        );
      }),
    );
    const mapCtx = makeContext({
      catalog: {
        episodes: customOnlyEps,
        stations: stations51,
        availability: [],
        metadata: {},
      },
      activeEpisode: customOnlyEps[0],
      stationMetaMap: new Map(stations51.map((s) => [s.iaga_code, s])),
      state: {
        ...INITIAL_ANALYSIS_STATE,
        episodeId: "custom_20251110_14",
        stationA: "LVV",
        stationB: "BEL",
      },
    });
    await act(async () => {
      root.render(
        <AnalysisContext.Provider value={mapCtx}>
          <StationMapPanel />
        </AnalysisContext.Provider>,
      );
    });
    expect(host.textContent).toContain("All Stations (51)");
    expect(host.textContent).toContain("Europe (37)");
    expect(host.textContent).toContain("Canada (12)");
  });
});
