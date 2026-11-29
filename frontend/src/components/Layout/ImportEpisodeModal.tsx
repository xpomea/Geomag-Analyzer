import React, { useEffect, useMemo, useRef, useState } from "react";
import { AlertTriangle, CheckCircle2, FolderOpen, Upload, X } from "lucide-react";
import { ApiError, importEpisode } from "../../api/client";
import type { ImportEpisodeResponse } from "../../api/types";
import { useAnalysis } from "../../store/AnalysisContext";
import { formatBytes } from "../../utils/formatters";

export const EPISODE_ID_REGEX = /^[a-z0-9][a-z0-9_-]{1,63}$/;
const MAX_IMPORT_BYTES = 250 * 1024 * 1024;

export interface SuggestedEpisodeMeta {
  episodeId: string;
  label: string;
  minDate: string | null;
  maxDate: string | null;
}

function isValidYyyymmdd(token: string): boolean {
  if (!/^\d{8}$/.test(token)) return false;
  const year = Number(token.slice(0, 4));
  const month = Number(token.slice(4, 6));
  const day = Number(token.slice(6, 8));
  if (year < 1900 || year > 2100 || month < 1 || month > 12 || day < 1 || day > 31) {
    return false;
  }
  const dt = new Date(Date.UTC(year, month - 1, day));
  return (
    dt.getUTCFullYear() === year &&
    dt.getUTCMonth() + 1 === month &&
    dt.getUTCDate() === day
  );
}

function formatIsoDate(yyyymmdd: string): string {
  return `${yyyymmdd.slice(0, 4)}-${yyyymmdd.slice(4, 6)}-${yyyymmdd.slice(6, 8)}`;
}

export function suggestEpisodeMetadataFromMinFiles(
  files: ReadonlyArray<{ name: string }>,
): SuggestedEpisodeMeta {
  const tokens: string[] = [];
  for (const file of files) {
    const base = file.name.split(/[\\/]/).pop() ?? file.name;
    const iagaMatch = base.match(/^[a-z0-9]{3}(\d{8})[a-z0-9]*\.min$/i);
    const candidate = iagaMatch?.[1] ?? base.match(/(\d{8})/)?.[1] ?? null;
    if (candidate && isValidYyyymmdd(candidate)) {
      tokens.push(candidate);
    }
  }
  if (tokens.length === 0) {
    return { episodeId: "", label: "", minDate: null, maxDate: null };
  }

  const sorted = Array.from(new Set(tokens)).sort();
  const first = sorted[0];
  const last = sorted[sorted.length - 1];
  const minDate = formatIsoDate(first);
  const maxDate = formatIsoDate(last);

  if (first === last) {
    return {
      episodeId: `custom_${first}`,
      label: `Custom ${minDate}`,
      minDate,
      maxDate,
    };
  }
  const suffix = first.slice(0, 6) === last.slice(0, 6) ? last.slice(6, 8) : last;
  return {
    episodeId: `custom_${first}_${suffix}`,
    label: `Custom ${minDate} .. ${maxDate}`,
    minDate,
    maxDate,
  };
}

export interface ImportEpisodeModalProps {
  isOpen: boolean;
  onClose: () => void;
}

export const ImportEpisodeModal: React.FC<ImportEpisodeModalProps> = ({
  isOpen,
  onClose,
}) => {
  const { refreshCatalog } = useAnalysis();

  const [episodeId, setEpisodeId] = useState("");
  const [label, setLabel] = useState("");
  const [idTouched, setIdTouched] = useState(false);
  const [labelTouched, setLabelTouched] = useState(false);

  const [minFiles, setMinFiles] = useState<File[]>([]);
  const [omniFiles, setOmniFiles] = useState<File[]>([]);
  const [ouluFiles, setOuluFiles] = useState<File[]>([]);
  const [solar1MagFiles, setSolar1MagFiles] = useState<File[]>([]);
  const [solar1SwipsFiles, setSolar1SwipsFiles] = useState<File[]>([]);

  const [enableDespike, setEnableDespike] = useState(true);
  const [runFullQc, setRunFullQc] = useState(true);
  const [overwrite, setOverwrite] = useState(false);

  const [submitting, setSubmitting] = useState(false);
  const [openingEpisode, setOpeningEpisode] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<ImportEpisodeResponse | null>(null);

  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const filesInputRef = useRef<HTMLInputElement | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    setEpisodeId("");
    setLabel("");
    setIdTouched(false);
    setLabelTouched(false);
    setMinFiles([]);
    setOmniFiles([]);
    setOuluFiles([]);
    setSolar1MagFiles([]);
    setSolar1SwipsFiles([]);
    setEnableDespike(true);
    setRunFullQc(true);
    setOverwrite(false);
    setSubmitting(false);
    setOpeningEpisode(false);
    setError(null);
    setResult(null);
  }, [isOpen]);

  const suggested = useMemo(() => suggestEpisodeMetadataFromMinFiles(minFiles), [minFiles]);

  const totalBytes = useMemo(() => {
    let total = 0;
    for (const group of [minFiles, omniFiles, ouluFiles, solar1MagFiles, solar1SwipsFiles]) {
      for (const f of group) {
        total += f.size;
      }
    }
    return total;
  }, [minFiles, omniFiles, ouluFiles, solar1MagFiles, solar1SwipsFiles]);

  const trimmedId = episodeId.trim();
  const isIdValid = EPISODE_ID_REGEX.test(trimmedId);
  const isSizeValid = totalBytes <= MAX_IMPORT_BYTES;

  if (!isOpen) {
    return null;
  }

  const handleMinSelection = (e: React.ChangeEvent<HTMLInputElement>) => {
    const rawFiles = Array.from(e.target.files ?? []);
    e.target.value = "";
    const filtered = rawFiles.filter((f) => /\.min$/i.test(f.name));
    if (rawFiles.length > 0 && filtered.length === 0) {
      setError("No .min files were found in the selected input.");
      return;
    }
    setError(null);
    setMinFiles(filtered);
    if (filtered.length > 0) {
      const nextMeta = suggestEpisodeMetadataFromMinFiles(filtered);
      if (!idTouched && nextMeta.episodeId) {
        setEpisodeId(nextMeta.episodeId);
      }
      if (!labelTouched && nextMeta.label) {
        setLabel(nextMeta.label);
      }
    }
  };

  const handleClose = () => {
    if (submitting || openingEpisode) return;
    if (result) {
      void refreshCatalog?.();
    }
    onClose();
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (submitting) return;
    setError(null);

    if (!isIdValid) {
      setError("Episode ID must match ^[a-z0-9][a-z0-9_-]{1,63}$ (lowercase, digits, _ or -).");
      return;
    }
    if (minFiles.length === 0) {
      setError("Please select at least one local INTERMAGNET .min file.");
      return;
    }
    if (!isSizeValid) {
      setError("Total selected files exceed the 250 MB upload limit.");
      return;
    }

    const formData = new FormData();
    formData.append("episode_id", trimmedId);
    formData.append("label", label.trim() || trimmedId);
    formData.append("overwrite", overwrite ? "true" : "false");
    formData.append("enable_despike", enableDespike ? "true" : "false");
    formData.append("run_full_qc", runFullQc ? "true" : "false");
    for (const file of minFiles) formData.append("min_files", file);
    for (const file of omniFiles) formData.append("omni_files", file);
    for (const file of ouluFiles) formData.append("oulu_files", file);
    for (const file of solar1MagFiles) formData.append("solar1_mag_files", file);
    for (const file of solar1SwipsFiles) formData.append("solar1_swips_files", file);

    setSubmitting(true);
    try {
      const resp = await importEpisode(formData);
      setResult(resp);
    } catch (err) {
      setError(err instanceof ApiError ? err.detail : (err as Error).message);
    } finally {
      setSubmitting(false);
    }
  };

  const handleOpenEpisode = async () => {
    if (!result || openingEpisode) return;
    setOpeningEpisode(true);
    try {
      await refreshCatalog?.(result.episode.episode_id);
      onClose();
    } finally {
      setOpeningEpisode(false);
    }
  };

  const dirAttrs = { webkitdirectory: "", directory: "" } as Record<string, string>;

  return (
    <div className="modal-backdrop" role="dialog" aria-modal="true" aria-labelledby="import-ep-title">
      <div className="modal-card modal-card-wide" data-testid="import-episode-modal">
        <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", gap: 8 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600, fontSize: 15 }}>
            <Upload size={16} color="var(--accent-primary)" />
            <span id="import-ep-title">Import Local Episode (Offline)</span>
          </div>
          <button
            type="button"
            className="btn btn-sm btn-icon"
            onClick={handleClose}
            disabled={submitting || openingEpisode}
            aria-label="Close import modal"
          >
            <X size={14} />
          </button>
        </div>

        {!result ? (
          <form onSubmit={(e) => void handleSubmit(e)} style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="hint-text">
              Select local IAGA-2002 <code>.min</code> files (max 31 days, 250 MB) and optional
              local OMNI, OULU NM, or SOLAR-1 files. Zero network requests are made.
            </div>

            <div className="field-label">
              <span>INTERMAGNET 1-min (.min) *</span>
              <div className="import-picker-row">
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => folderInputRef.current?.click()}
                  disabled={submitting}
                >
                  <FolderOpen size={13} />
                  <span>Select .min Folder</span>
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => filesInputRef.current?.click()}
                  disabled={submitting}
                >
                  <Upload size={13} />
                  <span>Select .min Files</span>
                </button>
                <span className="hint-text mono">
                  {minFiles.length > 0
                    ? `${minFiles.length} file(s) · ${formatBytes(totalBytes)}${
                        suggested.minDate ? ` · ${suggested.minDate}..${suggested.maxDate}` : ""
                      }`
                    : "No .min files selected"}
                </span>
              </div>
              <input
                ref={folderInputRef}
                type="file"
                multiple
                {...dirAttrs}
                style={{ display: "none" }}
                data-testid="import-min-folder-input"
                onChange={handleMinSelection}
              />
              <input
                ref={filesInputRef}
                type="file"
                multiple
                accept=".min"
                style={{ display: "none" }}
                data-testid="import-min-files-input"
                onChange={handleMinSelection}
              />
            </div>

            <div className="field-row">
              <label className="field-label">
                <span>Episode ID *</span>
                <input
                  type="text"
                  value={episodeId}
                  placeholder="custom_20251110_14"
                  data-testid="import-episode-id-input"
                  disabled={submitting}
                  onChange={(e) => {
                    setIdTouched(true);
                    setEpisodeId(e.target.value);
                  }}
                />
              </label>
              <label className="field-label">
                <span>Label</span>
                <input
                  type="text"
                  value={label}
                  placeholder="Nov 2025 Storm"
                  data-testid="import-episode-label-input"
                  disabled={submitting}
                  onChange={(e) => {
                    setLabelTouched(true);
                    setLabel(e.target.value);
                  }}
                />
              </label>
            </div>
            {trimmedId.length > 0 && !isIdValid && (
              <div className="hint-text" style={{ color: "var(--danger)" }}>
                ID must start with a-z/0-9 and use only lowercase letters, digits, _ or - (2–64 chars).
              </div>
            )}

            <div className="field-row">
              <label className="field-label">
                <span>OMNI 1-min (.asc / .parquet / .csv)</span>
                <input
                  type="file"
                  multiple
                  accept=".asc,.parquet,.csv"
                  data-testid="import-omni-files-input"
                  disabled={submitting}
                  onChange={(e) => setOmniFiles(Array.from(e.target.files ?? []))}
                />
                {omniFiles.length > 0 && (
                  <span className="hint-text mono">{omniFiles.length} file(s) selected</span>
                )}
              </label>
              <label className="field-label">
                <span>OULU NM 1-min (.csv)</span>
                <input
                  type="file"
                  multiple
                  accept=".csv"
                  data-testid="import-oulu-files-input"
                  disabled={submitting}
                  onChange={(e) => setOuluFiles(Array.from(e.target.files ?? []))}
                />
                {ouluFiles.length > 0 && (
                  <span className="hint-text mono">{ouluFiles.length} file(s) selected</span>
                )}
              </label>
            </div>

            <div className="field-row">
              <label className="field-label">
                <span>SOLAR-1 MAG (.csv, optional)</span>
                <input
                  type="file"
                  multiple
                  accept=".csv"
                  data-testid="import-solar1-mag-input"
                  disabled={submitting}
                  onChange={(e) => setSolar1MagFiles(Array.from(e.target.files ?? []))}
                />
              </label>
              <label className="field-label">
                <span>SOLAR-1 SWiPS (.csv, optional)</span>
                <input
                  type="file"
                  multiple
                  accept=".csv"
                  data-testid="import-solar1-swips-input"
                  disabled={submitting}
                  onChange={(e) => setSolar1SwipsFiles(Array.from(e.target.files ?? []))}
                />
              </label>
            </div>

            <div className="import-checkbox-row">
              <label className="import-check-item">
                <input
                  type="checkbox"
                  checked={enableDespike}
                  disabled={submitting}
                  onChange={(e) => setEnableDespike(e.target.checked)}
                />
                <span>Cross-station despike</span>
              </label>
              <label className="import-check-item">
                <input
                  type="checkbox"
                  checked={runFullQc}
                  disabled={submitting}
                  onChange={(e) => setRunFullQc(e.target.checked)}
                />
                <span>Full QC (plateaus, flatlines, steps)</span>
              </label>
              <label className="import-check-item">
                <input
                  type="checkbox"
                  checked={overwrite}
                  disabled={submitting}
                  onChange={(e) => setOverwrite(e.target.checked)}
                />
                <span>Overwrite existing</span>
              </label>
            </div>

            {error && (
              <div className="banner banner-danger" data-testid="import-error-banner">
                <AlertTriangle size={14} />
                <span>{error}</span>
              </div>
            )}

            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8, marginTop: 4 }}>
              <button type="button" className="btn" onClick={handleClose} disabled={submitting}>
                Cancel
              </button>
              <button
                type="submit"
                className="btn btn-primary"
                data-testid="import-submit-btn"
                disabled={submitting || minFiles.length === 0 || !isIdValid || !isSizeValid}
              >
                <Upload size={13} />
                <span>{submitting ? "Importing & Running QC…" : "Import Episode"}</span>
              </button>
            </div>
          </form>
        ) : (
          <div data-testid="import-qc-summary" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
            <div className="banner banner-info">
              <CheckCircle2 size={15} color="var(--ok)" />
              <span>
                Imported <strong>{result.episode.label}</strong> (<code>{result.episode.episode_id}</code>) ·{" "}
                {result.episode.n_days}d ({result.episode.start_utc} → {result.episode.end_utc})
              </span>
            </div>

            <div className="qc-summary-grid">
              <div className="qc-stat-card">
                <span className="kpi-label">Files / Stations</span>
                <span className="kpi-val">
                  {result.files_parsed} files · {result.stations_count} stations
                </span>
              </div>
              <div className="qc-stat-card">
                <span className="kpi-label">Duplicates Resolved (d&gt;q&gt;p&gt;v)</span>
                <span className="kpi-val">{result.duplicates_resolved}</span>
              </div>
              <div className="qc-stat-card">
                <span className="kpi-label">Despiked / Interpolated</span>
                <span className="kpi-val">
                  {Number(result.qc_summary.despiked_points ?? 0)} /{" "}
                  {Number(result.qc_summary.interpolated_points ?? 0)} pts
                </span>
              </div>
              <div className="qc-stat-card">
                <span className="kpi-label">Plateaus / Flatlines</span>
                <span className="kpi-val">
                  {Number(result.qc_summary.plateau_windows ?? 0)} win (
                  {Number(result.qc_summary.plateau_minutes ?? 0)}m) ·{" "}
                  {Number(result.qc_summary.flatline_windows ?? 0)} win (
                  {Number(result.qc_summary.flatline_minutes ?? 0)}m)
                </span>
              </div>
              <div className="qc-stat-card">
                <span className="kpi-label">Baseline Steps</span>
                <span className="kpi-val">{Number(result.qc_summary.baseline_steps ?? 0)}</span>
              </div>
              <div className="qc-stat-card">
                <span className="kpi-label">Auxiliary Streams</span>
                <span className="kpi-val">
                  OMNI: {result.episode.omni_available ? "yes" : "no"} · OULU:{" "}
                  {result.episode.oulu_available ? "yes" : "no"} · S1:{" "}
                  {result.episode.solar1_available ? "yes" : "no"}
                </span>
              </div>
            </div>

            {result.warnings.length > 0 && (
              <div className="banner banner-warn" style={{ flexDirection: "column", alignItems: "flex-start" }}>
                <strong>Warnings ({result.warnings.length})</strong>
                <ul style={{ margin: "2px 0 0 16px", padding: 0 }}>
                  {result.warnings.map((w, idx) => (
                    <li key={idx}>{w}</li>
                  ))}
                </ul>
              </div>
            )}

            <div style={{ display: "flex", justifyContent: "flex-end", gap: 8 }}>
              <button
                type="button"
                className="btn"
                onClick={handleClose}
                disabled={openingEpisode}
              >
                Close
              </button>
              <button
                type="button"
                className="btn btn-primary"
                data-testid="import-open-episode-btn"
                disabled={openingEpisode}
                onClick={() => void handleOpenEpisode()}
              >
                {openingEpisode ? "Opening…" : "Open Episode"}
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
