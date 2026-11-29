"""Offline custom episode import, deletion, and QC report router (/api/episodes)."""

from __future__ import annotations

import functools
import shutil
import tempfile
from pathlib import Path
from typing import Any

import anyio
from fastapi import APIRouter, HTTPException, Request
from starlette.datastructures import UploadFile

from geomag_etl.import_episode import (
    EpisodeConflictError,
    EpisodeExistsError,
    import_custom_episode,
    validate_episode_id,
)

from .data_store import NotFoundError
from .deps import CacheDep, JobManagerDep, SettingsDep, StoreDep
from .schemas import DeleteEpisodeResponse, EpisodeInfo, ImportEpisodeResponse

router = APIRouter(prefix="/api/episodes", tags=["episodes"])

MAX_IMPORT_BYTES = 250 * 1024 * 1024
MAX_IMPORT_DAYS = 31
MAX_MULTIPART_FILES = 2500
MAX_MULTIPART_FIELDS = 2500


def _parse_bool_field(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if not text:
        return default
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise HTTPException(status_code=400, detail=f"Invalid boolean field value: {value!r}")


def _form_optional_str(value: Any) -> str | None:
    if value is None or isinstance(value, UploadFile):
        return None
    text = str(value).strip()
    return text or None


def _collect_uploads(form: Any, keys: tuple[str, ...]) -> list[UploadFile]:
    collected: list[UploadFile] = []
    for key in keys:
        for item in form.getlist(key):
            if isinstance(item, UploadFile):
                if (item.filename or "").strip() == "" and (item.size or 0) == 0:
                    continue
                collected.append(item)
    return collected


def _sanitize_upload_filename(raw_name: str | None, *, fallback: str) -> str:
    cleaned = (raw_name or "").replace("\x00", "").replace("\\", "/").strip()
    name = Path(cleaned).name if cleaned else ""
    if not name or name in (".", ".."):
        return fallback
    return name


async def _stage_uploads(
    uploads: list[UploadFile],
    target_dir: Path,
    *,
    running_bytes: int,
    prefix: str,
) -> tuple[list[Path], int]:
    staged: list[Path] = []
    for idx, upload in enumerate(uploads):
        safe_name = _sanitize_upload_filename(
            upload.filename, fallback=f"{prefix}_{idx:04d}.dat"
        )
        sub_dir = target_dir / f"f{idx:04d}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        dest_path = sub_dir / safe_name
        with dest_path.open("wb") as out_fh:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                running_bytes += len(chunk)
                if running_bytes > MAX_IMPORT_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Total upload size exceeds limit of "
                            f"{MAX_IMPORT_BYTES // (1024 * 1024)} MB."
                        ),
                    )
                out_fh.write(chunk)
        staged.append(dest_path)
    return staged, running_bytes


@router.post("/import", response_model=ImportEpisodeResponse)
async def import_episode_endpoint(
    request: Request,
    settings: SettingsDep,
    store: StoreDep,
    cache: CacheDep,
    job_manager: JobManagerDep,
) -> ImportEpisodeResponse:
    """Import local INTERMAGNET .min files (and optional OMNI/OULU/SOLAR-1) offline."""
    try:
        form = await request.form(
            max_files=MAX_MULTIPART_FILES,
            max_fields=MAX_MULTIPART_FIELDS,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid multipart upload: {exc}") from exc

    all_uploads = [item for _, item in form.multi_items() if isinstance(item, UploadFile)]
    staging_dir: Path | None = None
    try:
        raw_ep_id = _form_optional_str(form.get("episode_id"))
        if raw_ep_id is None:
            raise HTTPException(status_code=400, detail="Missing required field 'episode_id'.")
        try:
            episode_id = validate_episode_id(raw_ep_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        label = _form_optional_str(form.get("label")) or episode_id
        overwrite = _parse_bool_field(form.get("overwrite"), default=False)
        enable_despike = _parse_bool_field(form.get("enable_despike"), default=True)
        run_full_qc = _parse_bool_field(form.get("run_full_qc"), default=True)
        start_date = _form_optional_str(form.get("start_date"))
        end_date = _form_optional_str(form.get("end_date"))

        builtin_ids = store.get_builtin_episode_ids()
        if episode_id in builtin_ids:
            raise HTTPException(
                status_code=409,
                detail=f"Episode ID {episode_id!r} conflicts with a built-in reference episode.",
            )

        assert settings.custom_episodes_dir is not None
        target_custom_dir = settings.custom_episodes_dir / episode_id
        if not overwrite and (
            store.get_custom_episode_dir(episode_id) is not None or target_custom_dir.exists()
        ):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Custom episode {episode_id!r} already exists. "
                    "Pass overwrite=true to replace it."
                ),
            )
        if overwrite and job_manager.has_active_jobs_for_episode(episode_id):
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Cannot overwrite episode {episode_id!r} while background WTC jobs are active."
                ),
            )

        min_uploads = _collect_uploads(form, ("min_files", "files"))
        if not min_uploads:
            raise HTTPException(
                status_code=400,
                detail="At least one INTERMAGNET .min file must be uploaded in 'min_files'.",
            )
        omni_uploads = _collect_uploads(form, ("omni_files", "omni_file"))
        oulu_uploads = _collect_uploads(form, ("oulu_files", "oulu_file"))
        s1_mag_uploads = _collect_uploads(form, ("solar1_mag_files", "solar1_mag_file"))
        s1_swips_uploads = _collect_uploads(form, ("solar1_swips_files", "solar1_swips_file"))

        staging_dir = Path(tempfile.mkdtemp(prefix="geomag_upload_"))
        total_bytes = 0
        min_paths, total_bytes = await _stage_uploads(
            min_uploads, staging_dir / "min", running_bytes=total_bytes, prefix="min"
        )
        omni_paths, total_bytes = await _stage_uploads(
            omni_uploads, staging_dir / "omni", running_bytes=total_bytes, prefix="omni"
        )
        oulu_paths, total_bytes = await _stage_uploads(
            oulu_uploads, staging_dir / "oulu", running_bytes=total_bytes, prefix="oulu"
        )
        s1_mag_paths, total_bytes = await _stage_uploads(
            s1_mag_uploads, staging_dir / "solar1_mag", running_bytes=total_bytes, prefix="s1mag"
        )
        s1_swips_paths, total_bytes = await _stage_uploads(
            s1_swips_uploads,
            staging_dir / "solar1_swips",
            running_bytes=total_bytes,
            prefix="s1swips",
        )

        known_regions = {
            str(st["iaga_code"]): str(st["region"])
            for st in store.get_stations(station_type="magnetometer")
        }

        import_fn = functools.partial(
            import_custom_episode,
            episode_id,
            label,
            min_paths,
            omni_paths=omni_paths,
            oulu_paths=oulu_paths,
            solar1_mag_paths=s1_mag_paths,
            solar1_swips_paths=s1_swips_paths,
            out_root=settings.custom_episodes_dir,
            start_date=start_date,
            end_date=end_date,
            enable_despike=enable_despike,
            run_full_qc=run_full_qc,
            max_days=MAX_IMPORT_DAYS,
            overwrite=overwrite,
            known_station_regions=known_regions,
            builtin_episode_ids=builtin_ids,
        )
        try:
            result = await anyio.to_thread.run_sync(import_fn)
        except EpisodeExistsError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except EpisodeConflictError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if overwrite:
            cache.invalidate_episode(episode_id)
        store.reload()
        ep_info = EpisodeInfo(**store.require_episode(episode_id))
        return ImportEpisodeResponse(
            episode=ep_info,
            stations_count=result.stations_count,
            files_parsed=result.files_parsed,
            duplicates_resolved=result.duplicates_resolved,
            qc_summary=result.qc_summary,
            warnings=list(result.warnings),
        )
    finally:
        for upload in all_uploads:
            try:
                await upload.close()
            except Exception:
                pass
        if staging_dir is not None:
            shutil.rmtree(staging_dir, ignore_errors=True)


@router.delete("/{episode_id}", response_model=DeleteEpisodeResponse)
def delete_custom_episode(
    episode_id: str,
    settings: SettingsDep,
    store: StoreDep,
    cache: CacheDep,
    job_manager: JobManagerDep,
) -> DeleteEpisodeResponse:
    """Delete a user-imported custom episode and invalidate its cached artifacts."""
    ep = store.require_episode(episode_id)
    if ep.get("source") != "custom":
        raise HTTPException(
            status_code=403,
            detail=f"Built-in episode {episode_id!r} cannot be deleted.",
        )
    if job_manager.has_active_jobs_for_episode(episode_id):
        raise HTTPException(
            status_code=409,
            detail=f"Cannot delete episode {episode_id!r} while background WTC jobs are active.",
        )

    ep_dir = store.get_custom_episode_dir(episode_id)
    assert settings.custom_episodes_dir is not None
    if ep_dir is None or ep_dir.resolve().parent != settings.custom_episodes_dir.resolve():
        raise NotFoundError(f"Custom episode directory not found for {episode_id!r}")

    if ep_dir.exists():
        shutil.rmtree(ep_dir)
    invalidated = cache.invalidate_episode(episode_id)
    store.reload()
    return DeleteEpisodeResponse(
        episode_id=episode_id,
        deleted=True,
        invalidated_cache_entries=invalidated,
    )


@router.get("/{episode_id}/qc")
def get_episode_qc_report(
    episode_id: str,
    store: StoreDep,
) -> dict[str, Any]:
    """Return full qc_report.json for custom episodes or availability summary for built-in."""
    ep = store.require_episode(episode_id)
    if ep.get("source") == "custom":
        report = store.get_episode_qc_report(episode_id)
        if report is None:
            raise NotFoundError(f"QC report not found for custom episode {episode_id!r}")
        return {**report, "episode_id": episode_id, "source": "custom"}

    avail = store.get_availability(episode_id=episode_id)
    return {
        "episode_id": episode_id,
        "source": "builtin",
        "qc_report_available": False,
        "summary": {
            "stations_present": len({row["station_iaga"] for row in avail}),
            "availability_rows": len(avail),
            "despiked_points": sum(int(row.get("despiked_count") or 0) for row in avail),
            "interpolated_points": sum(int(row.get("interpolated_count") or 0) for row in avail),
            "f_only_missing_rows": sum(int(row.get("f_only_missing_count") or 0) for row in avail),
        },
    }
