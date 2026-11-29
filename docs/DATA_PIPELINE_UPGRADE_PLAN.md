# Инженерный план апгрейда пайплайна данных, унифицированного QC и автономной дозагрузки

**Проект:** Магистерская диссертация по Прикладной математике (ОНУ) — `GeoMag Analyzer` + `ml_research/`  
**Целевой документ:** `docs/DATA_PIPELINE_UPGRADE_PLAN.md` (рабочая спецификация для поэтапной реализации последующими ИИ-агентами)  
**Статус:** Утверждённый инженерный план проектирования (исходный код на данном этапе не изменяется)  
**Базис верификации:** Прямой read-only аудит `backend/geomag_core/`, `backend/geomag_etl/`, `backend/geomag_api/`, `frontend/src/`, `packaging/`, `tests/`, `ml_research/` и фактических артефактов Фаз 0–3 (`phase2_gate_report.json`).

---

## Содержание

1. [Верифицированный аудит проблем, скрытых багов и противоречий (Ground Truth)](#1-верифицированный-аудит-проблем-скрытых-багов-и-противоречий-ground-truth)
2. [Архитектурные границы, временное снятие заморозки `backend/` и явные Non-Goals](#2-архитектурные-границы-временное-снятие-заморозки-backend-и-явные-non-goals)
3. [Контракт единого слоя контроля качества `backend/geomag_core/qc.py`](#3-контракт-единого-слоя-контроля-качества-backendgeomag_coreqcpy)
4. [Контракт обобщённого `backend/geomag_etl` и хранилища `data/custom_episodes/`](#4-контракт-обобщённого-backendgeomag_etl-и-хранилища-datacustom_episodes)
5. [Контракт `backend/geomag_api`, `workers.py`, `cache.py`, `packaging/` и офлайн-UI `frontend/`](#5-контракт-backendgeomag_api-workerspy-cachepy-packaging-и-офлайн-ui-frontend)
6. [Контракт интеграции в `ml_research/`, анализ скорости `M1` и автономный загрузчик](#6-контракт-интеграции-в-ml_research-анализ-скорости-m1-и-автономный-загрузчик)
7. [Пошаговый план атомарных задач (`U1.1` – `U5.4`) и Exit Gates](#7-пошаговый-план-атомарных-задач-u11--u54-и-exit-gates)
8. [Матрица рисков и инженерные меры защиты (`DR1` – `DR12`)](#8-матрица-рисков-и-инженерные-меры-защиты-dr1--dr12)

---

## 1. Верифицированный аудит проблем, скрытых багов и противоречий (Ground Truth)

Все дефекты и зависимости ниже подтверждены прямым чтением исходного кода репозитория `c:\Programming\Projects\ONU_Thesis`.

### 1.1. Дефекты и ограничения в `backend/geomag_core/` и `backend/geomag_etl/`

| Компонент и точное место | Выявленная проблема (верифицировано в коде) | Последствия на многомесячных / произвольных данных |
|---|---|---|
| `backend/geomag_etl/config.py:58-118` | Жёсткий кортеж `EPISODES` (4 эпизода октября 2026) и таблица `_DATE_TO_EPISODE`. | Невозможно собрать произвольные даты без правки констант; `omni.py:61` и `oulu.py:40` возвращают `<NA>` / бросают `ValueError`. |
| `backend/geomag_etl/intermagnet.py:214,228` | **Скрытый баг приоритета качества:** `min_files = sorted(rglob("*.min"))` и слепая перезапись `parsed_by_station_date[(iaga, file_date)] = rec`. Поскольку лексикографически `'d' < 'p' < 'q' < 'v'`, **низкокачественный файл `v` молча перезаписывает `d`/`q`/`p`!** | Потеря откалиброванных `Definitive`/`Quasi-Definitive` данных при наличии оперативных дубликатов. |
| `backend/geomag_etl/intermagnet.py:175,227` | `region = path.parent.parent.name` и фолбэк `quality_code = path.name[-8].lower()`. | Ломается при плоском импорте `.min`-файлов из произвольной папки (в `region` попадает имя случайной родительской папки, а станция пропадает из `ControlSidebar`!). |
| `backend/geomag_core/conventions.py:299-411` | `despike_station_network`: (1) глобальный MAD по всему ряду `n`, (2) Python-цикл `for t in range(1, n-1): for c in range(3):` (~22 млн итераций при `T=150k, N=49`), (3) детектор снимает только 1-минутные шипы (`d_in * d_out < 0`), пропуская многоминутные приборные плато (`VAL` 84м, `OTT` 31м, `MEA` 50м, `IZN` 4м+4м), залипания (flatline) и ступеньки базы внутри длинного ряда. | Деградация порогов MAD на спокойных месяцах, многоминутное время работы деспайкера и пропуск приборных дефектов в ML-датасет и UI. |
| `backend/geomag_etl/omni.py:72-75`, `oulu.py:20-78`, `solar_wind.py:44-84` | Все 3 загрузчика требуют жёсткие относительные пути внутри `GeoMag_Storms_Dataset_Oct-2026/` и бросают `FileNotFoundError` / `ValueError` при отсутствии файлов или несовпадении с `EPISODES`. | Нельзя переиспользовать для импорта исторических бурь (без `SOLAR-1`) или импорта «только INTERMAGNET + OMNI». |

### 1.2. Дефекты и скрытые риски в `backend/geomag_api/`, `packaging/`, `tests/` и `frontend/`

| Компонент и точное место | Выявленная проблема (верифицировано в коде) | Критичность и решение |
|---|---|---|
| `backend/geomag_api/data_store.py:591-595, 701-705` | `load_solar1` и `load_oulu` фильтруют единый DataFrame из `data/processed/` по `episode_id`. На эпизоде без `SOLAR-1` или `OULU` срез пуст → `slice_utc_mask` бросает `ValueError("Requested UTC window contains 0 samples...")` → FastAPI возвращает **HTTP 422**! `Solar1Series` в `schemas.py:94-104` даже не имеет поля `available: bool`. | **Высокая.** Сделать `SOLAR-1` и `OULU` опциональными по контракту `OMNI` (`available: false`, пустой `series: {}`, диагностический `warning`). |
| `backend/geomag_api/workers.py:54` & `jobs.py:367` | **Скрытый баг #1 (Tier 3 WTC на кастомных эпизодах):** spawn-воркер жёстко читает `processed_dir / "geomag" / f"{episode_id}.parquet"`. Любой запуск XWT/WTC на кастомном эпизоде из `data/custom_episodes/` упадёт с `FileNotFoundError`! | **Критическая.** Передавать в `worker_params` точный путь `geomag_parquet_path` из `store.resolve_geomag_parquet_path(episode_id)` (с фолбэком на `processed_dir` для обратной совместимости unit-тестов). |
| `backend/geomag_api/routes_cross.py:59-71`, `routes_jobs.py:102-118`, `cache.py` | **Скрытый баг #2 (отравление `user_cache/`):** `build_phase1_cache_key` и `build_wtc_cache_key` хешируют `(core_version, episode_id, ...)`, но не содержимое эпизода. При удалении и повторном импорте кастомного эпизода с тем же `episode_id` (но новыми файлами/QC) API вернёт устаревший `.npz` из `user_cache/`! | **Высокая.** (а) Для `source == "custom"` добавлять `episode_sha256` в `qc_params` (НЕ трогая ключи эталонных эпизодов `data/processed/`!), (б) вызывать `CacheManager.invalidate_episode(episode_id)` при удалении/перезаписи кастомного эпизода. |
| `backend/geomag_api/config.py:45-94` | В установленном frozen-режиме (`C:\Program Files\GeoMagAnalyzer` без `portable.mode`) корень приложения недоступен на запись (`_internal/` всегда read-only). | **Высокая.** Резолвер `resolve_default_custom_episodes_dir`: `REPO_ROOT/data/custom_episodes` в dev-режиме и `<app_dir>/data/custom_episodes` в portable-режиме (если доступен на запись), с фолбэком в `user_data_dir/custom_episodes` для Program Files + env `GEOMAG_CUSTOM_EPISODES_DIR`. |
| `packaging/geomag_analyzer.spec:43-62` & `backend/pyproject.toml:10-19` | **Скрытый баг #3 (сборка Windows `.exe`):** `hiddenimports` НЕ включает `collect_submodules("geomag_etl")` и `multipart`/`python_multipart`, а `python-multipart` отсутствует в `pyproject.toml` `dependencies` (хотя стоит в `.venv`). При сборке портативного `.exe` импорт эпизодов упадёт с `ModuleNotFoundError`! | **Критическая.** Добавить `python-multipart>=0.0.9` в `backend/pyproject.toml`, а `collect_submodules("geomag_etl")` и `"multipart"`, `"python_multipart"` в `packaging/geomag_analyzer.spec`. |
| `tests/integration/conftest.py:20-30` | **Скрытый баг #4 (изоляция автотестов):** `make_test_client` изолирует `user_data_dir`, но НЕ изолирует `custom_episodes_dir`. После импорта любого реального кастомного эпизода в `data/custom_episodes/` интеграционный тест `test_catalog_endpoints_full_metadata` (`assert len(episodes) == 4, len(stations) == 50`) сломается! | **Критическая.** Передавать `custom_episodes_dir=tmp_path / "custom_episodes"` по умолчанию в `make_test_client`. |
| `frontend/src/components/Layout/ControlSidebar.tsx:47-54,109-131` | **Скрытый баг #5:** селекторы Station A/B рендерят только `<optgroup label="Europe">` и `<optgroup label="Canada">`. Любая импортированная станция с другим `region` становится невидимой в UI! | **Средняя.** Добавить динамическую группу `<optgroup label="Other">` для прочих регионов. |
| `frontend/src/components/SyncedCharts/SpaceWeatherPanel.tsx:31-69`, `AnalysisContext.tsx:405-410`, `mapProjection.ts:30-67`, `analysisReducer.ts:87` | `SpaceWeatherPanel` берёт `Bz/|B|/|Vx|/Pdyn` и ось `timestamps_utc` только из `shiftedSolar1` (без `SOLAR-1` графики ломаются/пустуют, даже если загружен `OMNI`!). В `mapProjection.ts` зашиты строки `"All 49 (153°)"`, `"Europe (37)"`, `"Canada (12)"`. В `analysisReducer.ts` зашит `episodeId: "storm_20261009_11"`. В `chartLifecycle.test.tsx` и `stationMap.test.tsx` мокается `AnalysisContextValue`. | **Средняя.** Безопасный фолбэк `SpaceWeatherPanel` на `OMNI` при `solar1.available == false` и чистый empty-state без вспомогательных рядов; убрать хардкод чисел `49/37/12` и жёсткого `episodeId`; новые поля `AnalysisContextValue` (`refreshCatalog?`) делать опциональными ради 100% обратной совместимости `vitest`. |
| Starlette `MultiPartParser` (дефолт `max_files=1000`) | **Скрытый риск #6:** при офлайн-импорте 21–31-суточного эпизода по 49 станциям число `.min`-файлов (`~1029–1519`) превышает дефолтный лимит `max_files=1000` в Starlette и даёт HTTP 400. | **Средняя.** В эндпоинте импорта использовать `await request.form(max_files=2500, max_fields=2500)` + явный лимит длительности UI-импорта (`≤ 31` сут., `≤ 250 МБ`). |

### 1.3. Дефекты и узкие места в `ml_research/`

| Компонент и точное место | Выявленная проблема (верифицировано в коде) | Критичность и решение |
|---|---|---|
| `ml_research/geomag_ml/data/ingest_extended.py:521-524` | **Подтверждённый баг перезаписи `base_npz`:** `take = chunk_valid \| (~valid_ep[pos])` перезаписывает уже деспайкнутые значения из `base_npz` сырыми внешними `.min`-файлами при пересечении дат (например, `2026-07..10` перекрывает 10 дней октября 2026!), оставляя `M_despiked` рассинхронизированным. | **Критическая.** Перевести на политику `base_overlap_policy="keep_base"` (`take = (~valid_ep[pos]) & chunk_valid`) или явный апгрейд только при строго лучшем коде качества с повторным прогоном QC. |
| `ml_research/geomag_ml/data/ingest_extended.py:501-535, 678-691` | (1) Вообще не запускается деспайкер; (2) скаляр `f_scalar_nT` отбрасывается и не передаётся в автодетектор плато; (3) `oulu_files` ожидает столбцы `timestamp_utc`/`delta_n_pct` и падает на сырых CSV Oulu NM (`Timestamp`, `CorrectedCountRate[cts/min]`). | **Критическая.** Подключить единый `geomag_core.qc` (чанкованный деспайкер + плато по `F` и соседям + flatline + ступеньки базы) и `geomag_etl.oulu.parse_oulu_csv`; сохранять отчёт `auto_qc` в `.meta.json`. |
| `ml_research/geomag_ml/data/preprocessing.py:223-239` | `BaselineEstimator(mode="target_kp_quiet_night")` строит линейный вековой тренд OLS **даже для безбазисных станций** (`GCK`, `NCK`, `has_baseline=False`) и экстраполирует линейный тренд через многомесячные разрывы (например, 8 мес. от `Jul–Oct 2026` к `Nov 2025`), что искажает `B0` на `15–50+ нТл`. | **Высокая.** Запретить вековой тренд при `has_baseline == False`; добавить `secular_mode="piecewise_local_quiet"` с локально-робастной привязкой по ближайшим спокойным дням `Kp ≤ 2` внутри временных блоков. |
| `ml_research/geomag_ml/data/splits.py:290-382` + `train.py:260` + `run_baselines.py:241` + `evaluate.py:106` | `build_block_temporal_split` умеет только слепую хронологическую долю `60/20/20` (в итоге `val` может оказаться чисто спокойным без бурь!), а `train.py`/`run_baselines.py`/`evaluate.py` не пробрасывают `split_kwargs` из YAML в `create_splits`! | **Высокая.** Добавить `split_ranges` (явные диапазоны дат), проверку `require_storm_and_quiet_in_all`, проброс `split_kwargs` в CLI-скриптах и сохранение `split_kwargs` в `config.json`. |
| `ml_research/geomag_ml/eval/evaluator.py:120-138` + `baselines.py:614-646` + `cross_attn_vm.py:240-337` | **Узкое место скорости `M1` на большом `test` (~40k мин):** `49` проходов × `40 000` строк = `1.96M` инференсов! На `T_test = 40k`: `CrossAttnVM` займёт `~75 мин` на CPU (`~2.2 мин` на T4), `TemporalCrossAttnVM` (`W=64`) — `~15–25 мин` на T4 и `> 8 ч` на CPU; `RidgeSchur` при `> 10k` паттернах пропусков уходит в цикл `1.96M` итераций. | **Высокая.** 3-уровневая оптимизация (§6.4): точная формула ранга-3 LOO для `RidgeSchur` (40×), предвычисление `h_temp` в Фазе 4 (49×), `eval_m1_stride` (дефолт `1` для Oct-2026, `5` для `T_test >= 20k`, `1` для финалистов/`T5.4`), CUDA AMP и ленивый итератор `M1`. |
| `ml_research/scripts/pack_for_cloud.py:55-190` | Требует обязательный `.npz` внутри zip с лимитом `25 МБ`. Расширенный датасет (`~150 сут.`, `T ≈ 215k`) весит `~110–160 МБ` — гонять его при каждой правке кода непрактично. | **Средняя.** Добавить флаг `--no-dataset` (архив кода `< 1 МБ` + отдельная однократная загрузка `.npz` как Kaggle Dataset). |
| `ml_research/scripts/check_phase2_gate.py:80-87` | `_discover_runs` падает с `ValueError: Inconsistent dataset_sha256`, если в `artifacts/` одновременно лежат прогоны трека Oct-2026 и расширенного датасета. | **Средняя.** Добавить фильтр `--dataset-sha` / `--dataset-tag` / `--protocol` и рекомендованное разделение подкаталогов (`artifacts/` vs `artifacts_extended/`). |

---

## 2. Архитектурные границы, временное снятие заморозки `backend/` и явные Non-Goals

### 2.1. Временное окно изменений `backend/` и протокол обратной заморозки

В `docs/ML_EXECUTION_PLAN.md` (§2) ранее действовал запрет на изменение `backend/`, `frontend/`, `tests/`. На время исполнения этапов **`U1`–`U3`** данного плана этот запрет **осознанно и временно снимается** для устранения структурного разрыва архитектуры данных:

1. **Этапы `U1`–`U3` (открытое окно `backend/` + `frontend/` + `packaging/` + `tests/`):**
   - Создаётся единый модуль `backend/geomag_core/qc.py`, обобщается `backend/geomag_etl/`, обновляются `backend/geomag_api/`, `packaging/geomag_analyzer.spec`, минимальный офлайн-интерфейс в `frontend/`.
   - **НЕПРИКОСНОВЕННЫЙ КОНТУР:** папка `GeoMag_Storms_Dataset_Oct-2026/` и папка `data/processed/` остаются **100% неизменяемыми** (проверяется по SHA-256 всех 8 файлов `data/processed/` до и после `U1–U3`!).
   - Все существующие тесты `tests/unit/`, `tests/integration/`, `tests/verification/` и `frontend` (`vitest`) обязаны проходить на **100% без ослабления проверок**.
2. **Закрытие Exit Gate `U3` → повторная заморозка `backend/`:**
   - После прохождения полного регрессионного прогона `pytest` + `vitest` + проверки SHA-256 `data/processed/` и портативной сборки (при необходимости) `backend/`, `frontend/`, `tests/` и `data/processed/` **снова переводятся в режим `read-only` (заморожены)** на всё время ML-экспериментов `U4–U5` и Фаз 1–6 `ML_EXECUTION_PLAN.md`.

### 2.2. Сквозная архитектура единого пайплайна данных

```text
                    ┌─────────────────────────────────────────────────────┐
                    │       ЕДИНОЕ ЯДРО QC: backend/geomag_core/qc.py     │
                    │  • despike_station_network_chunked (7d+6h, vec)     │
                    │  • detect_instrumental_plateaus (|Δ(‖XYZ‖−F)| + nb) │
                    │  • detect_flatlines (stuck 3-axis / 1-axis sensor)  │
                    │  • detect_baseline_steps (night-MLT med vs nb Δm)   │
                    └──────────────────────────┬──────────────────────────┘
                                               │
                    ┌──────────────────────────┴──────────────────────────┐
                    │     ОБОБЩЁННЫЙ ETL: backend/geomag_etl/             │
                    │  • dedup (station, date) по приоритету d > q > p > v│
                    │  • динамическая группировка дат в эпизоды           │
                    │  • опциональные OMNI / OULU / SOLAR-1 по UTC        │
                    │  • import_episode.py (CLI + Python API)             │
                    └──────┬───────────────────────┬──────────────────────┘
                           │                       │
         ┌─────────────────▼─────────────────┐     │
         │     GeoMag Analyzer (100% OFFLINE)│     │
         │  data/processed/ (read-only Oct26)│     │
         │         +                         │     │
         │  data/custom_episodes/<ep_id>/    │     │
         │  (импорт через CLI или UI-модалку │     │
         │   отдельных штормовых эпизодов)   │     │
         └───────────────────────────────────┘     │
                                                   ▼
         ┌────────────────────────────────────────────────────────────────┐
         │         ml_research/ (изолированный ML-контур)                 │
         │  1. scripts/fetch_external_data.py (автономный CLI-загрузчик:  │
         │     INTERMAGNET GIN/HAPI 49 ст. d>q>p>v, OMNI HRO, GFZ Kp,OULU)│
         │  2. ml_research/data_external/ (сырые ~149 сут., git-ignored)  │
         │  3. geomag_ml/data/ingest_extended.py ──► core_bridge.import_qc│
         │  4. ml_research/data_cache/geomag_ml_ext2025_2026_v1.npz       │
         │     (~110–160 МБ → Kaggle Dataset; код < 1 МБ --no-dataset)    │
         └────────────────────────────────────────────────────────────────┘
```

### 2.3. Жёсткие Non-Goals (строго ЗАПРЕЩЕНО в рамках данного этапа)

1. **ЗАПРЕЩЕНО** встраивать интернет-загрузчик, HAPI/GIN-клиент, скрейпер или любые внешние HTTP-запросы внутрь `backend/geomag_api/` или `frontend/` — `GeoMag Analyzer` остаётся **100% офлайн-приложением** (требование `packaging/e2e_verify.py` CDP Fetch block сохраняется безоговорочно).
2. **ЗАПРЕЩЕНО** встраивать ONNX-модели или PyTorch-инференс в UI `GeoMag Analyzer`.
3. **ЗАПРЕЩЕНО** переделывать графики `frontend/` под многомесячный стриминг / даунсэмплинг на 150+ дней: UI работает с отдельными штормовыми эпизодами (до 31 суток); многомесячный датасет (~149 суток) живёт исключительно в `ml_research/data_cache/*.npz`.
4. **ЗАПРЕЩЕНО** изменять, перезаписывать или удалять файлы в `data/processed/` и `GeoMag_Storms_Dataset_Oct-2026/`.

---

## 3. Контракт единого слоя контроля качества `backend/geomag_core/qc.py`

### 3.1. Обратная совместимость и структура модуля

- Создаётся чистый NumPy/SciPy-модуль `backend/geomag_core/qc.py` (без зависимостей от FastAPI/SQLite/pandas, импортируется и в `backend/geomag_etl/`, и через `core_bridge.import_qc()` в `ml_research/`).
- В `backend/geomag_core/conventions.py` функция `despike_station_network(...)` сохраняет **точную текущую сигнатуру** и делегирует вызов в `geomag_core.qc.despike_station_network(...)`.
- В `backend/geomag_core/__init__.py` экспортируются новые публичные сущности (`QCReport`, `QCInterval`, `BaselineStepEvent`, `despike_station_network_chunked`, `detect_instrumental_plateaus`, `detect_flatlines`, `detect_baseline_steps`, `run_network_qc`).
- **Инвариант паритета с эталоном октября 2026:** на 2–3-суточных эпизодах `GeoMag_Storms_Dataset_Oct-2026` новый векторизованный `despike_station_network` (и `despike_station_network_chunked` с `chunk_minutes=10080 >= 4320`) обязан давать **побитово идентичные** массивы `cleaned` и `flags` (ровно те же 10 точек: `VAL` 3, `OTT` 3, `MEA` 3, `IZN` 1, и 0 ложных срабатываний на SC `ABK`).

### 3.2. Алгоритмические спецификации четырёх детекторов

#### 1) Чанкованный векторизованный кросс-станционный деспайкер (`despike_station_network_chunked`)

```python
def despike_station_network_chunked(
    station_xyz: dict[str, np.ndarray],
    station_coords: dict[str, tuple[float, float]],
    *,
    chunk_minutes: int = 10_080,      # 7 суток
    overlap_minutes: int = 360,       # 6 часов с каждой стороны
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
```

- **Разбиение на чанки:** если `n <= chunk_minutes`, выполняется ровно один чанк `[0, n)` (полный паритет с `despike_station_network`). Если `n > chunk_minutes`, ряд разбивается на перекрывающиеся окна `[c_start, c_end)` с шагом `step = chunk_minutes - 2 * overlap_minutes` (минимум `step >= 1440`), причём в итоговые `cleaned`/`flags` записывается только внутренняя зона `[keep_lo, keep_hi)` (на первом чанке от `0`, на последнем до `n`, на промежуточных от `c_start + overlap_minutes` до `c_end - overlap_minutes`).
- **Защита MAD на спокойных месяцах:** локальный чанковый MAD `1.4826 * median(|d1 - med|)` по 7-суточному окну (с полом `mad_floor_nT = 0.5`) адаптируется к текущему уровню активности недели (спокойная неделя vs буревая неделя), не позволяя спокойному 3-месячному фону схлопнуть MAD в бурю и наоборот.
- **Ускорение (векторизованный предфильтр):** вместо Python-цикла по всем `T` точкам для каждой станции сначала в NumPy вычисляются `d_in = xyz[1:-1] - xyz[:-2]`, `d_out = xyz[2:] - xyz[1:-1]`, `resid = |xyz[1:-1] - 0.5*(xyz[:-2] + xyz[2:])|` и булева маска кандидатов `(d_in * d_out < 0) & (min(|d_in|, |d_out|) > jump_thr) & (resid > resid_thr)`. Локальный Hampel `±5 мин` и кросс-станционная проверка по `n_neighbors` соседям запускаются **только на `np.flatnonzero(cand_any_comp)`**. Целевое время на `T = 150 000, N = 49`: **`< 3 с` на CPU**.

#### 2) Автодетектор многоминутных приборных сбоев и плато (`detect_instrumental_plateaus`)

```python
@dataclass(frozen=True)
class QCInterval:
    station_iaga: str
    start_idx: int          # inclusive
    end_idx: int            # exclusive
    reason: str             # "f_residual_plateau" | "neighbor_residual_plateau" | "flatline" | "baseline_step"
    max_metric_nT: float
    channel: str            # "F" | "X" | "Y" | "Z" | "XYZ"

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
) -> tuple[dict[str, np.ndarray], list[QCInterval]]:
```

- **Канал A (проверка векторно-скалярной согласованности `‖XYZ‖ − F`):**
  - Применяется там, где `station_f[code]` конечен и `has_valid_baseline` (`‖meanXYZ‖ ≥ 10 000 нТл`).
  - Вычисляется `r_F(t) = sqrt(X² + Y² + Z²) - F(t)`. Для защиты от медленного дрейфа калибровки между компонентным и протонным датчиками из `r_F(t)` вычитается робастный опорный уровень (медиана по скользящему чанку/эпизоду или суточная медиана `r_F` при наличии `>= 120` валидных точек; если сбой занимает `< 30%` чанка, медиана чанка не смещается).
  - Точки с `|r_F(t) - ref_F(t)| > f_resid_thresh_nT` (по умолчанию `25.0 нТл`) помечаются как `f_anomaly`. Это напрямую и с 0% ложных срабатываний от геофизических бурь ловит **`VAL` (`84 мин`)**, **`OTT` (`70.6 нТл`)** и **`MEA` (`261.3 нТл`)**!
  - Дополнительно, если `F` пропадает непосредственно в окне вокруг серии `despiked_flags` (кейс обслуживания `OTT 13:38..14:15`), это усиливает чувствительность Канала B внутри этого окна.
- **Канал B (кросс-станционная невязка против ближайших соседей — для станций без `F`, как `LON`/`IZN`, и при пропадании `F`):**
  - Для каждой станции `i` выбираются до `n_neighbors = 3` ближайших соседей с расстоянием `<= max_neighbor_km` (`1500 км`) и совпадающим широтным поясом (`|MLat_i| < 60°` ↔ `< 60°`, или `>= 60°` ↔ `>= 60°` с фолбэком на ближайших при разреженной Канаде).
  - Для каждой компоненты `c ∈ {X, Y, Z}` на чанке `<= 7 сут.` оцениваются вариации относительно локальной робастной базы (суточная/чанковая медиана) и кросс-станционная невязка `e_{i,c}(t) = ΔB_{i,c}(t) - median_{nb}(ΔB_{nb,c}(t))`, а также мера согласия соседей `spread_{nb,c}(t) = max(|ΔB_{nb,c}(t) - median_{nb}|)`.
  - Порог адаптивен к поясу и расстоянию до ближайшего соседа `d_NN`: на средних широтах (`|MLat| < 60°`, `d_NN <= 600 км`) порог `thr = max(nb_resid_min_nT, nb_mad_mult * mad_e)` (`>= 45 нТл`), на авроральных станциях или при `d_NN > 600 км` (Канада, `GUI`) порог повышается (`nb_resid_auroral_nT = 120 нТл` и линейная надбавка по `d_NN`), чтобы **никогда не ложно срабатывать на локальных авроральных суббурях** (`ABK`, `HRN`, `YKC`, `MEA`)!
  - Сбой подтверждается при `|e_{i,c}(t)| > thr` **И** `spread_{nb,c}(t) <= max(15.0, nb_agree_ratio * |e_{i,c}(t)|)` (соседи спокойны / согласны, выброс строго на одной станции!).
- **Сборка интервалов:** объединение масок Каналов A и B → морфологическое слияние разрывов `<= merge_gap_min` (`5 мин`) → фильтрация отрезков длиной `>= min_run_min` (`2 мин`, либо `>= 1 мин` если примыкает к `despiked_flags`) → расширение границ на `±pad_edge_min` (`2 мин`), захватывающее рампы входа/выхода (например `VAL 09:19..09:20` и `IZN 07:10`).
- **Калибровочная проверка на октябре 2026:** детектор обязан автоматически находить все 5 известных приборных окон (`VAL 2026-10-09`, `OTT 2026-10-22`, `MEA 2026-10-23`, `IZN 2026-10-23`, `IZN 2026-10-30`) при уровне ложных срабатываний `< 0.05%` на чистых буревых минутах остальных станций!

#### 3) Детектор «залипания» датчика (`detect_flatlines`)

```python
def detect_flatlines(
    station_xyz: dict[str, np.ndarray],
    *,
    min_run_all3_min: int = 15,
    min_run_single_axis_min: int = 30,
    eps_nT: float = 1e-3,
) -> tuple[dict[str, np.ndarray], list[QCInterval]]:
```

- Вычисляются первые разности `d1 = np.abs(np.diff(xyz, axis=0))` строго на парах конечных значений.
- **3-осевое залипание:** любой непрерывный отрезок длиной `>= min_run_all3_min` (`15 мин`), где одновременно `|ΔX| <= eps_nT`, `|ΔY| <= eps_nT`, `|ΔZ| <= eps_nT` (охватывает `start..end` включительно, т.е. `run_len + 1` точек).
- **1-осевое залипание:** непрерывный отрезок длиной `>= min_run_single_axis_min` (`30 мин`), где одна компонента заморожена (`|Δc| <= eps_nT`), в то время как сумма стандартных отклонений двух других компонент `> 1.0 нТл` (исключает искусственно-синтетический случай абсолютно плоского нулевого фона в тестах, когда все 3 оси проверяются правилом 1).

#### 4) Посуточный (по ночным медианам) детектор ступенек базовой линии (`detect_baseline_steps`)

```python
@dataclass(frozen=True)
class BaselineStepEvent:
    station_iaga: str
    component: str              # "X" | "Y" | "Z"
    date_before: str            # YYYY-MM-DD
    date_after: str             # YYYY-MM-DD
    raw_step_nT: float          # Δm_{i,d}
    neighbor_median_step_nT: float
    residual_step_nT: float     # Δm_{i,d} - median_nb(Δm_{nb,d})
    n_neighbors_used: int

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
) -> tuple[dict[str, np.ndarray], list[BaselineStepEvent]]:
```

- **Алгоритм защиты от ложных срабатываний на `Dst/SYM-H`:**
  1. Для каждой станции `i` вычисляется `MLT(t)` через `geomag_core.mlt.compute_mlt_array`. Для каждых UTC-суток `d` строится ночная медиана `m_{i,d} ∈ R^3` по чистым минутам (`MLT ∈ [22, 24) ∪ [0, 4]` при `n >= min_night_points_per_day`; если ночных точек `< 60`, но суточных `>= 240`, используется фолбэк суточной медианы с пометкой, иначе день пропускается).
  2. Для каждой пары последовательных валидных суток `(d_prev, d_curr)` станции `i` (включая **внутри непрерывного многомесячного эпизода** и **на стыках эпизодов**) вычисляется сырой сдвиг `Δm_{i} = m_{i, d_curr} - m_{i, d_prev}`.
  3. Для тех же двух суток `(d_prev, d_curr)` вычисляются сдвиги `Δm_{nb}` у до `n_neighbors = 5` ближайших соседей в том же широтном поясе (`|MLat| < 60°` или `>= 60°`, `dist <= max_neighbor_km`).
  4. Вычисляется кросс-станционная невязка сдвига `δ_i = Δm_i - median_nb(Δm_nb)`. При реальной геомагнитной буре (`Dst = -150 нТл`) все среднеширотные соседи проседают синхронно (`Δm_i ≈ -110 нТл`, `median_nb(Δm_nb) ≈ -105 нТл` → `|δ_i| ≈ 5 нТл` — **НЕ срабатывает!**). При перекалибровке/ступеньке вариационной станции (`LON@ep3: +72 нТл`, `SFS@ep1: +61 нТл`) соседи не сдвигаются (`median_nb ≈ 0 нТл` → `|δ_i| ≈ 61..72 нТл > 25 нТл` — **гарантированно детектируется!**).
  5. Условие флага: `|δ_{i,c}| > step_thresh_nT` И `|Δm_{i,c}| > step_thresh_nT` И `MAD_nb(Δm_{nb,c}) <= max(10.0, neighbor_mad_ratio * |δ_{i,c}|)`.
  6. Возвращаются список `BaselineStepEvent` и посуточная булева маска `step_anomaly_mask[code]` (отмечающая аномальный смещённый сегмент относительно модального/опорного уровня станции: для временного смещения вроде `SFS@ep1` помечается только смещённый интервал, для необратимой ступеньки — меньший по длительности сегмент или сегмент после ступеньки, управляемо политикой `variation_step_policy`).

#### 5) Единый фасад `run_network_qc(...) -> QCReport`

Объединяет все 4 этапа в детерминированной последовательности:
1. `despike_station_network_chunked` (до интерполяции коротких пропусков),
2. `interpolate_short_gaps(..., max_gap=3)` (сохраняя `is_valid_xyz` исходным, как в §3.2),
3. `detect_flatlines`,
4. `detect_instrumental_plateaus` (с использованием `F` и `despiked_flags`),
5. `detect_baseline_steps` (на очищенных от плато/flatline точках, чтобы 84-мин плато `VAL` не искажало дневную медиану!).

Возвращает структурированный `QCReport` с методом `.to_summary_dict()` (JSON-сериализуемый, одинаково используется в `qc_report.json` кастомного эпизода, в модалке UI и в `.meta.json["auto_qc"]` в `ml_research/`!).

---

## 4. Контракт обобщённого `backend/geomag_etl` и хранилища `data/custom_episodes/`

### 4.1. Обобщение модулей `backend/geomag_etl/`

1. **`backend/geomag_etl/config.py`:**
   - Сохранить `EPISODES` (и экспортировать синоним `OCT2026_EPISODES = EPISODES`), `date_to_episode_id`, `get_episode_spec`, `OMNI_HRO_COLUMNS`, `OULU_STATION_META` — 100% обратная совместимость.
   - Добавить `QUALITY_PRIORITY: dict[str, int] = {"d": 4, "q": 3, "p": 2, "v": 1}` и `DEFAULT_CUSTOM_EPISODES_DIR = REPO_ROOT / "data" / "custom_episodes"`.
2. **`backend/geomag_etl/intermagnet.py`:**
   - Добавить `infer_station_region(lat_deg, lon_deg, *, parent_hint=None, known_station_regions=None) -> str`: сначала проверяет `known_station_regions` (49 эталонных станций), затем валидный `parent_hint` из `{"Europe", "Canada"}`, затем географическую эвристику (`lon_deg < -30.0 and lat_deg >= 35.0 -> "Canada"`, `-30.0 <= lon_deg <= 60.0 and lat_deg >= 25.0 -> "Europe"`, иначе `"Other"`).
   - Исправить извлечение `quality_code` в `parse_iaga2002_file`: сначала по заголовку `Data Type`, затем по regex `^([a-z0-9]{3})(\d{8})([dqpv])min\.min$`, затем безопасный фолбэк `"v"` (без уязвимого `path.name[-8]`).
   - Добавить `deduplicate_iaga_records(records: Sequence[tuple[Path, IagaDayRecord]]) -> tuple[dict[tuple[str, str], tuple[Path, IagaDayRecord]], list[dict]]`: при дубликате `(iaga_code, file_date)` выбирает строго файл с максимальным `(QUALITY_PRIORITY[q], valid_vector_count, -path_str)` и возвращает лог разрешённых дубликатов.
   - Использовать `deduplicate_iaga_records` внутри `process_intermagnet` (на `GeoMag_Storms_Dataset_Oct-2026` дубликатов 0 → результат побитово идентичен!).
3. **`backend/geomag_etl/episodes.py` (новый модуль):**
   - `group_dates_into_episode_specs(dates, *, max_gap_days=0, episode_id_override=None, label_override=None) -> list[EpisodeSpec]`: динамически группирует смежные календарные сутки в эпизоды (или собирает все переданные даты в один именованный эпизод при явном импорте через `import_episode`).
   - `align_auxiliary_by_utc(...)`: общие утилиты привязки `OMNI`, `OULU` и `SOLAR-1` к минутной UTC-сетке произвольного эпизода.
4. **`backend/geomag_etl/omni.py`, `oulu.py`, `solar_wind.py`:**
   - `parse_omni_hro_file(path, *, date_to_episode_fn=date_to_episode_id)`: параметр с дефолтом сохраняет 100% совместимость и позволяет передавать `date_to_episode_fn=None` или кастомный маппер. Добавить `parse_omni_any(path)` (`.asc` HRO, `.parquet`, `.csv`).
   - `oulu.py`: выделить `parse_oulu_csv(path)` (поддерживает оба формата столбцов: нативный `Timestamp`/`CorrectedCountRate[cts/min]` и нормализованный `timestamp_utc`/`delta_n_pct`) и `normalize_oulu_for_episode(df, ep_timestamps, *, episode_id, quiet_window_minutes=360)`. Существующая `process_oulu` использует их без изменения поведения на Oct-2026.
   - `solar_wind.py`: параметризовать `build_episode_minute_grid(episodes=EPISODES)` и `parse_solar1_mag_csvs` / `parse_solar1_swips_csvs` (опциональные списки путей, не падают если не переданы в `import_episode`).
5. **`backend/geomag_etl/import_episode.py` (новый CLI + библиотечный API):**
   - CLI:
     ```powershell
     python -m geomag_etl.import_episode `
       --episode-id storm_20251110_14 `
       --label "Nov 2025 G4 + GLE 77" `
       --min-dir ml_research/data_external/intermagnet `
       --start-date 2025-11-10 --end-date 2025-11-14 `
       --omni ml_research/data_external/omni/omni_min_202511.asc `
       --oulu ml_research/data_external/oulu/OULU_NM_1min_20251110-20251114.csv `
       --out-root data/custom_episodes
     ```
   - Библиотечная функция `import_custom_episode(episode_id, label, min_paths, *, omni_paths=(), oulu_paths=(), solar1_mag_paths=(), solar1_swips_paths=(), out_root=DEFAULT_CUSTOM_EPISODES_DIR, start_date=None, end_date=None, enable_despike=True, run_full_qc=True, max_days=31, overwrite=False, known_station_regions=None) -> CustomEpisodeImportResult`.

### 4.2. Контракт хранилища `data/custom_episodes/` (строго отдельно от `data/processed/`)

```text
data/
├── processed/                      # НЕИЗМЕНЯЕМЫЙ ЭТАЛОН Oct-2026 (read-only!)
│   ├── catalog.sqlite
│   ├── geomag/storm_202610*.parquet
│   ├── solar_wind/{solar1_l1_1min,omni_bsn_1min}.parquet
│   └── cosmic_rays/oulu_nm_1min.parquet
└── custom_episodes/                # Догруженные пользователем эпизоды (read-write)
    └── <episode_id>/               # Валидация regex: ^[a-z0-9][a-z0-9_-]{1,63}$
        ├── episode_manifest.json   # Атомарно записанный манифест эпизода
        ├── geomag.parquet          # Точная Arrow-схема data/processed/geomag/*.parquet
        ├── qc_report.json          # Полный отчёт QCReport (спайки, плато, flatline, шаги)
        ├── omni_bsn_1min.parquet   # Опционально (если передан OMNI)
        ├── oulu_nm_1min.parquet    # Опционально (если передан OULU)
        └── solar1_l1_1min.parquet  # Опционально (если передан SOLAR-1)
```

**Контракт `episode_manifest.json`:**
- `schema_version`: `"1.0"`
- `episode_id`, `label`, `start_utc`, `end_utc`, `n_minutes`, `n_days`
- `source`: `"custom"`
- `solar1_available: bool`, `omni_available: bool`, `oulu_available: bool`, `oulu_baseline_cpm: float | null`
- `content_sha256: str` (SHA-256 от отсортированных байт `geomag.parquet` + `qc_report.json` + присутствующих aux parquet — используется в `cache_key` для предотвращения коллизий кэша!)
- `imported_utc: str`, `dedup_resolved_count: int`, `warnings: list[str]`
- `qc_summary`: `{despiked_points, interpolated_points, plateau_windows, plateau_minutes, flatline_windows, flatline_minutes, baseline_steps}`
- `stations`: список записей по схеме таблицы `stations` (`iaga_code, station_name, station_type, region, lat_deg, lon_deg, elev_m, orig_format, has_baseline, mean_vec_norm_nT, days_present, source_of_data, cutoff_rigidity_gv, barometric_coeff`)
- `availability`: список записей по схеме таблицы `availability`

**Атомарность записи и защита от конфликтов:**
- Запись выполняется во временную папку `out_root / f".tmp_{episode_id}_{pid}_{uuid}"` → затем атомарный `os.replace` / swap на `out_root / episode_id`.
- Запрещено создавать `episode_id`, совпадающий с любым эталонным эпизодом из `data/processed/catalog.sqlite` (HTTP `409` / `ValueError`).
- В `geomag.parquet` кастомного эпизода сохраняется **точно та же схема столбцов**, что в `data/processed/geomag/*.parquet` (`timestamp_utc, station_iaga, x_nT, y_nT, z_nT, f_scalar_nT, is_valid_xyz, is_interpolated, was_despiked`), плюс опциональный булев столбец `is_qc_clean` (читатели `DataStore` и `workers.py` не ломаются, а QC-окна зафиксированы и в `qc_report.json`). **Многоминутные плато не интерполируются линейно** (чтобы не создавать фальшивые волны в спектральном анализе).

---

## 5. Контракт `backend/geomag_api`, `workers.py`, `cache.py`, `packaging/` и офлайн-UI `frontend/`

### 5.1. `backend/geomag_api/config.py` и `data_store.py`

1. **`ApiSettings` (`config.py`):**
   - Добавить `custom_episodes_dir: Path | None = None` и функцию `resolve_default_custom_episodes_dir(user_data_dir: Path) -> Path`:
     - если `GEOMAG_CUSTOM_EPISODES_DIR` задан — использовать его;
     - если `not sys.frozen` (dev-режим) — `get_app_dir() / "data" / "custom_episodes"`;
     - если `sys.frozen` и `(get_app_dir() / PORTABLE_MARKER_FILENAME).is_file()` и `_is_writable_target(get_app_dir() / "data" / "custom_episodes")` — `get_app_dir() / "data" / "custom_episodes"`;
     - иначе (установка в `Program Files`, read-only `<app_dir>`) — `user_data_dir / "custom_episodes"`.
2. **`DataStore` (`data_store.py`):**
   - Сигнатура: `DataStore(processed_dir: Path, custom_episodes_dir: Path | None = None)` (дефолт `None` сохраняет 100% обратную совместимость прямых вызовов `DataStore(processed_dir)` в существующих тестах!).
   - **Объединение каталогов:**
     - Читает `processed_dir/catalog.sqlite` в режиме `?mode=ro`: всем эталонным эпизодам присваиваются `source="builtin"`, `solar1_available=True`, `oulu_available=True`.
     - Если `custom_episodes_dir` существует, сканирует `<custom_episodes_dir>/*/episode_manifest.json` (пропуская скрытые `.tmp_*` и битые манифесты с предупреждением в лог, отвергая коллизии с built-in `episode_id`).
     - `stations`: эталонные 50 станций сохраняют канонические метаданные; новые станции из кастомных эпизодов добавляются в `self._stations` в алфавитном порядке `iaga_code`; `availability` конкатенируется.
     - `episodes`: сортируются по `start_utc`.
   - **Опциональность `SOLAR-1`, `OMNI` и `OULU` (устранение всех 422):**
     - `load_solar1(episode_id, ...)`: если `not ep.get("solar1_available", True)` или нет строк для `episode_id`, возвращает валидный dict с `available=False`, `timestamps_utc=ep_ts[sl_mask]`, `series={}`, пустыми/нулевыми флагами и `warning=f"SOLAR-1 L1 data are not available for {episode_id}."` — **никаких `ValueError`/422!**
     - `load_oulu(episode_id, ...)`: если `not ep.get("oulu_available", True)` или нет строк, возвращает `available=False`, `timestamps_utc=ep_ts[sl_mask]`, `baseline_cpm=None`, массивы `NaN` той же длины и `warning=f"OULU NM data are not available for {episode_id}."` — **никаких 422!**
     - `load_omni(episode_id, ...)`: для `source == "custom"` читает `<custom_ep_dir>/omni_bsn_1min.parquet` (если есть); при отсутствии возвращает `available=False` с корректным предупреждением (не упоминающим `"Oct 4-5 and Oct 9-11 only"` для кастомных эпизодов).
   - **Вспомогательные методы и перезагрузка:**
     - `resolve_geomag_parquet_path(episode_id) -> Path` (возвращает `processed_dir/geomag/<id>.parquet` или `custom_episodes_dir/<id>/geomag.parquet`).
     - `get_episode_content_sha256(episode_id) -> str | None` (`None` для `builtin`, SHA-256 из манифеста для `custom`).
     - `reload() -> None`: под `self._lock` атомарно очищает `_geomag_cache`, `_d0_cache`, `_custom_sw_cache` и перечитывает каталог из `processed_dir` + `custom_episodes_dir`.

### 5.2. `schemas.py`, `workers.py`, `cache.py`, `jobs.py`, `routes_episodes.py`

1. **`schemas.py` (строго обратно-совместимые расширения):**
   - `EpisodeInfo`: добавить поля с дефолтами `solar1_available: bool = True`, `oulu_available: bool = True`, `source: Literal["builtin", "custom"] = "builtin"`, `qc_summary: dict[str, Any] | None = None`.
   - `Solar1Series`: добавить `available: bool = True`, `warning: str | None = None`.
   - `OuluSeries`: добавить `warning: str | None = None`.
   - Новые схемы: `ImportEpisodeResponse(episode: EpisodeInfo, stations_count: int, files_parsed: int, duplicates_resolved: int, qc_summary: dict[str, Any], warnings: list[str])`, `DeleteEpisodeResponse(episode_id: str, deleted: bool, invalidated_cache_entries: int)`.
2. **`workers.py` & `jobs.py`:**
   - В `routes_jobs.py::submit_wtc_job`: добавить в `worker_params["geomag_parquet_path"] = str(store.resolve_geomag_parquet_path(req.episode_id))`.
   - В `workers.py::_load_station_series_for_worker`: принимать `parquet_path: Path | None = None`; если передан — читать его напрямую (иначе фолбэк `processed_dir / "geomag" / f"{episode_id}.parquet"`).
   - В `jobs.py`: добавить `JobManager.has_active_jobs_for_episode(episode_id: str) -> bool` (проверяет активные `queued`/`running`/`cancelling` задачи по `params["episode_id"]`).
3. **`cache.py`, `routes_cross.py`, `routes_jobs.py` (защита `user_cache/` от устаревшего кэша):**
   - В `routes_cross.py` и `routes_jobs.py`: для кастомных эпизодов (`ep_sha = store.get_episode_content_sha256(episode_id)` не `None`) включать `"episode_sha256": ep_sha` в `qc_params` перед вызовом `build_phase1_cache_key` / `build_wtc_cache_key`. Для эталонных эпизодов `data/processed/` `qc_params` не меняется ни на байт!
   - В `cache.py`: добавить `CacheManager.invalidate_episode(episode_id: str) -> int` — под `self._lock` находит в `runtime.sqlite:cache_index` все строки, где `json.loads(params_json).get("episode_id") == episode_id`, удаляет соответствующие `.npz` из `user_cache/` и строки из `cache_index`.
4. **Эндпоинты управления эпизодами (`backend/geomag_api/routes_episodes.py`, подключённый в `main.py`):**
   - `POST /api/episodes/import`:
     - Парсит `multipart/form-data` через `form = await request.form(max_files=2500, max_fields=2500)` (снимает дефолтный потолок Starlette 1000 файлов!).
     - Валидирует `episode_id` по `^[a-z0-9][a-z0-9_-]{1,63}$` (защита от path traversal), проверяет суммарный размер загрузки `<= 250 МБ`, санирует имена файлов через `Path(upload.filename).name` (с уникальным префиксом при одинаковых именах из подпапок) во временной папке, запускает `import_custom_episode(..., max_days=31)` в `anyio.to_thread.run_sync` (не блокируя event loop!), при `overwrite=True` сначала проверяет отсутствие активных WTC-задач (`409`) и инвалидирует старый кэш, затем вызывает `store.reload()`.
     - **Никаких URL/сетевых скачиваний:** эндпоинт принимает исключительно загруженные локальные файлы!
   - `DELETE /api/episodes/{episode_id}`:
     - Если эпизод `source == "builtin"` → HTTP `403 Forbidden`.
     - Если эпизод не найден → HTTP `404 Not Found`.
     - Если `job_manager.has_active_jobs_for_episode(episode_id)` → HTTP `409 Conflict`.
     - Удаляет папку `custom_episodes_dir / episode_id`, вызывает `cache.invalidate_episode(episode_id)` и `store.reload()`.
   - `GET /api/episodes/{episode_id}/qc`: возвращает сохранённый `qc_report.json` для кастомного эпизода (или `404` / базовую сводку для built-in).

### 5.3. Упаковка Windows (`packaging/` и `backend/pyproject.toml`)

- В `backend/pyproject.toml`: добавить `"python-multipart>=0.0.9"` в `dependencies`.
- В `packaging/geomag_analyzer.spec`: добавить `collect_submodules("geomag_etl")` и `"multipart"`, `"python_multipart"` в `hiddenimports`.
- `packaging/build_windows.py` продолжает упаковывать в `_internal/` **только** `data/processed/` и `frontend/dist/` (пользовательские `data/custom_episodes/` никогда не попадают в дистрибутив!).
- В `tests/integration/conftest.py`: `make_test_client` по умолчанию передаёт `custom_episodes_dir=tmp_path / "custom_episodes"`.

### 5.4. Прагматичный офлайн-UI (`frontend/src/`)

1. **`api/types.ts` & `api/client.ts`:**
   - Синхронизировать типы (`EpisodeInfo`, `Solar1Series`, `OuluSeries`, `ImportEpisodeResponse`, `DeleteEpisodeResponse`).
   - Добавить `importEpisode(formData: FormData)` (через `requestJson`, который не перезаписывает `Content-Type` для `FormData`!) и `deleteEpisode(episodeId: string)`.
2. **`store/analysisReducer.ts` & `store/AnalysisContext.tsx`:**
   - Убрать жёсткую привязку к `"storm_20261009_11"` при пустом/перезагруженном каталоге: при инициализации/перезагрузке каталога выбирать предпочтительный эпизод если он есть, иначе `cat.episodes[0]`; защитить все `useEffect` проверкой `if (!catalog || !state.episodeId) return;`.
   - Добавить в `AnalysisContextValue` опциональные методы `refreshCatalog?: (selectEpisodeId?: string) => Promise<void>` и `removeCustomEpisode?: (episodeId: string) => Promise<void>` (опциональность гарантирует, что `chartLifecycle.test.tsx` и `stationMap.test.tsx` компилируются без правок!).
   - При переключении на новый импортированный эпизод (или после удаления текущего): если `state.stationA` / `state.stationB` отсутствуют в новом каталоге, автоматически переключать их на первые доступные магнитометры эпизода.
   - В `shiftedSolar1` (`AnalysisContext.tsx:405`): при `rawSpaceWeather.solar1.available === false` не запускать баллистический сдвиг (возвращать `{solar1: rawSpaceWeather.solar1, meanDelayMin: 0, minDelayMin: 0, maxDelayMin: 0}`).
3. **`components/SyncedCharts/SpaceWeatherPanel.tsx`:**
   - Если `solar1.available === true` — поведение 100% прежнее.
   - Если `solar1.available === false` и `omni?.available === true` — автоматически отрисовывать `OMNI Bz GSM`, `OMNI |B|`, `OMNI Vsw` (`flow_speed_kms` / `|vx_gse_kms|`), `OMNI Pdyn` на верхних двух подграфиках, бейдж `"SOLAR-1 unavailable · OMNI (BSN)"` вместо задержки L1→BSN, и корректно экспортировать CSV!
   - Если `oulu?.available === false` — показывать бейдж `"OULU unavailable"`.
   - Если все три источника недоступны (импорт только INTERMAGNET) — рендерить аккуратную офлайн-заглушку без падения ECharts и без пустых осей.
4. **`components/Layout/ControlSidebar.tsx` & `ImportEpisodeModal.tsx`:**
   - В `ControlSidebar`:
     - Динамический `<optgroup label="Other">` для станций вне Europe/Canada.
     - Блок `SOLAR-1 Shift (L1 → BSN)` показывает приглушённую подсказку `"SOLAR-1 unavailable for this episode"` и отключает кнопки сдвига, если `rawSpaceWeather?.solar1?.available === false`.
     - Рядом с выбором `Episode`: кнопка **`+ Import`** (открывает `ImportEpisodeModal`) и кнопка удаления **`Delete`** (видна строго для `activeEpisode?.source === "custom"`, с подтверждением!).
   - Новая минимальная модалка **`frontend/src/components/Layout/ImportEpisodeModal.tsx`** (~180–240 строк):
     - Поля `Episode ID` (автогенерация из дат выбранных `.min` файлов, валидация `a-z0-9_-`) и `Label`.
     - Офлайн-выбор локальных файлов: кнопка «Select `.min` folder» (`<input type="file" multiple webkitdirectory>`) + альтернативный выбор нескольких `.min` файлов (`accept=".min"`), плюс опциональные локальные файлы `OMNI (.asc/.parquet/.csv)`, `OULU (.csv)`, `SOLAR-1 (.csv)`.
     - После отправки — отображение **QC-сводки** (число файлов/станций, разрешённых дубликатов `d>q>p>v`, снятых спайков, найденных плато/flatline/ступенек базы, предупреждений) и кнопка «Open Episode».
     - **0 сетевых полей/URL/кнопок скачивания.**
5. **`utils/mapProjection.ts` & `components/StationMap/StationMapPanel.tsx`:**
   - Заменить захардкоженные подписи `"All 49 (153°)"`, `"Europe (37)"`, `"Canada (12)"` на не зависящие от числа 49 (`"All Stations"`, `"Europe"`, `"FLR Chain"`, `"Canada"`, опционально с динамическим счётчиком `magnetometers.length` в `StationMapPanel`).

---

## 6. Контракт интеграции в `ml_research/`, анализ скорости `M1` и автономный загрузчик

### 6.1. Перевод `ml_research/geomag_ml/data/ingest_extended.py` на общий `geomag_core.qc` / `geomag_etl`

1. **Расширение `core_bridge.py`:**
   - Добавить `import_qc()` → импортирует `geomag_core.qc` (read-only).
   - Расширить `import_etl_parsers()` функциями `deduplicate_iaga_records`, `infer_station_region`, `parse_omni_any`, `parse_oulu_csv`, `QUALITY_PRIORITY`.
2. **Исправление бага перезаписи `base_npz` и включение полного QC в `ingest_extended.py`:**
   - Ввести явный параметр конфига `base_overlap_policy: "keep_base" | "higher_quality_only"` (по умолчанию `"keep_base"`).
   - В режиме `"keep_base"`: все `(t, station)` позиции, уже валидные в `base_npz` (`base_valid_mask[t, i] == True`), **никогда не перезаписываются** внешними `.min`-файлами (`take = (~valid_ep[pos]) & chunk_valid`).
   - Внешние `.min`-файлы предварительно дедуплицируются через `deduplicate_iaga_records` по приоритету `d > q > p > v`.
   - Для каждого эпизода в оперативной памяти вместе с `X_ep (T_ep, N, 3)` сохраняется скаляр **`F_ep (T_ep, N)`** (`rec.f_scalar_nT`), не записываемый в `.npz` (контракт 21 ключа `NPZ_DTYPE_SPEC` в `schema.py` сохраняется на 100%!), но передаваемый в `geomag_core.qc.run_network_qc(...)`!
   - На всех новых (не входящих в `base_npz`) сегментах выполняется единый `run_network_qc`:
     - `despike_station_network_chunked` (7д чанки + 6ч перекрытие) → обновляет `X_raw` и `M_despiked`;
     - `interpolate_short_gaps(..., max_gap=3)` → обновляет `M_interpolated`;
     - `detect_flatlines` + `detect_instrumental_plateaus` (с использованием `F_ep` и соседей) → автоматически исключаются из `M_qc_clean` (поверх ручных `qc_exclusions` из YAML!);
     - `detect_baseline_steps` (посуточные ночные медианы против соседей, вкл. внутри 123-суточного непрерывного блока!) → исключаются из `M_qc_clean` при `variation_step_policy="flag_qc_exclude"` и фиксируются в `.meta.json`.
   - В `.meta.json` добавляется структурированный блок `"auto_qc"`: `{qc_version, dedup_resolved, despiked_count, plateau_intervals, flatline_intervals, baseline_step_events, excluded_qc_minutes}`.
   - Поддержка сырых Oulu NM CSV в `oulu_files` через `geomag_etl.oulu.parse_oulu_csv` + вычисление `delta_n_pct` относительно спокойного базового уровня блока (`Kp ≤ 2` или первых 6 ч блока).
   - Опциональный фильтр `station_whitelist: "from_base" | list[str] | null` (по умолчанию `"from_base"` для расширенного датасета `N=49` — гарантирует строгую совместимость `N=49` с `oct2026_undespiked_v1.npz` и `T5.4`!).

### 6.2. Обновление `ml_research/geomag_ml/data/preprocessing.py`

1. **Запрет линейного векового тренда для безбазисных станций (`has_baseline=False`: `GCK`, `NCK`):**
   - В `BaselineEstimator.fit`: ветка линейного тренда выполняется строго при `bool(has_base[i]) == True`. Для `has_baseline == False` всегда `secular_slope_nT_per_day_[i] = 0.0`.
2. **Кусочно-постоянная / локально-робастная привязка `B0` для разнесённых исторических блоков:**
   - Добавить параметр `secular_mode: Literal["auto", "none", "linear_full_field", "piecewise_local_quiet"] = "auto"` (при `"auto"` и `use_secular_trend=True` сохраняется совместимость с существующими тестами `linear_full_field`; в расширенных конфигах явно задаётся `secular_mode: "piecewise_local_quiet"`).
   - **Алгоритм `piecewise_local_quiet` (строго 0% утечки `test`):**
     - В `fit(dataset, train_idx)`:
       - На `train_idx` отбираются чистые спокойные ночные точки (`M_qc_clean & Kp <= 2.0 & |SYM-H| <= 15 & MLT ∈ [22..24) ∪ [0..4]`, с каскадным фолбэком как в текущем коде).
       - Временная шкала спокойных точек `train` разбивается на временные кластеры (разрыв `> block_gap_days = 14 сут.` или по календарным окнам `anchor_window_days = 30 сут.` внутри непрерывного 123-суточного блока).
       - Для каждой станции `i` и каждого кластера/окна `b` (с `>= 60` точками) сохраняется якорь `(anchor_center_unix_s[b], B0_anchor[i, b] ∈ R^3)` (медиана по спокойным ночам окна `b` строго из `train_idx`).
     - В `transform(...)`:
       - Для каждой точки `t` в эпизоде/блоке выбирается ближайший по времени `train`-якорь `b*` (при наличии двух якорей с обеих сторон внутри одного непрерывного блока `<= 45 сут.` — линейная интерполяция между соседними якорями для full-field станций и кусочно-постоянный ближайший якорь для `has_baseline=False`!).
       - **Для разнесённых исторических блоков (`Nov 2025`, `Jan 2026`):** при правильном проектировании сплита (§6.3) спокойный префикс блока (`2025-11-05..08`, `2026-01-14..16`, отделённый `>= 24 ч` purge-зазором от тестовой бури!) входит в `train_idx` → `fit()` автоматически формирует точный `Nov 2025` и `Jan 2026` якорь строго без утечки `test`!
       - Если же в каком-то тестовом блоке нет `train`-якоря ближе `max_anchor_dist_days = 45 сут.` (например, при внешнем тесте нового исторического года): включается явный фолбэк `distant_block_policy = "causal_quiet_prefix"` (медиана первых спокойных ночных часов блока до начала бури, если `Kp <= 2` доступен, иначе `causal_initial_6h`), с записью в лог.
     - Сериализация в `scaler.json` (`to_dict` / `from_dict`) сохраняет `secular_mode` и `local_anchors` с побитовой воспроизводимостью `transform()`.

### 6.3. Обновление `ml_research/geomag_ml/data/splits.py` и CLI-скриптов

1. **Явные границы дат и гарантия бурь + спокойных дней в `train`, `val`, `test`:**
   - Расширить `build_block_temporal_split` параметрами:
     - `split_ranges: dict[str, list[tuple[str, str]]] | None = None` — явные UTC-диапазоны `[start_utc, end_utc]` для `"train"`, `"val"`, `"test"`.
     - `require_storm_and_quiet_in_all: bool = False` — при `True` проверяет, что в каждом из `train`, `val`, `test` есть как минимум `min_quiet_minutes` (`>= 1440`) спокойных минут (`EVENT_FLAG_QUIET` или `Kp <= 2`) И как минимум `min_storm_minutes` (`>= 720`) штормовых минут (`EVENT_FLAG_STORM` или `Kp >= 5`), иначе бросает `ValueError` (гарантирует, что `val` никогда не окажется чисто спокойным!).
   - **Незыблемые инварианты:**
     - Все минуты с `EVENT_FLAG_ECLIPSE` (вкл. `2026-08-12`) и `EVENT_FLAG_SPE` (вкл. `2025-11-11` GLE 77) принудительно закрепляются в `test_idx`, а их окрестность `±purge_gap_min` (`>= 1440 мин`) вычищается из `train_idx` и `val_idx` (`assert_no_eclipse_spe_in_train_or_val`).
     - `validate_split_temporal_gap` проверяет `min_gap_sec >= 86400` между всеми 3 парами сплитов.
2. **Рекомендованная схема разбиения для расширенного датасета (~149 сут.):**

| Сплит | Включаемые временные интервалы (ориентир, уточняется по реальному Kp/Dst после скачивания) | Состав и роль |
|---|---|---|
| **`train`** (~92–98 сут., ~64%) | `2025-11-05..2025-11-08` (спокойный якорь Nov 2025); `2026-01-14..2026-01-25` (спокойный якорь + G4 буря Jan 2026); `2026-07-01..2026-08-10` (лето: спокойный фон + летние бури); `2026-08-14..2026-09-14` (спокойный фон + бури) | Обеспечивает спокойные ночные якоря `Kp ≤ 2` в каждом временном блоке (`Nov 2025`, `Jan 2026`, `Jul–Sep 2026`), сезонный охват `DOY` и сильные бури (вкл. Jan 2026 G4). |
| **`val`** (~21–24 сут., ~15%) | `2026-09-16..2026-10-08` (спокойный фон конца сентября + буря `2026-10-04..05` и др. сентябрьские возмущения) | Строго отделён `>= 24 ч` purge-зазорами (`Sep 15`, `Oct 09` или `Oct 07`); содержит **и спокойные дни, и реальную бурю** для несмещённого early stopping! |
| **`test`** (~26–30 сут., ~20% ≈ `37–43k мин`) | `2025-11-10..2025-11-18` (**G4 буря + SPE/GLE 77 `2025-11-11`**); `2026-08-11..2026-08-13` (**Полное солнечное затмение `2026-08-12`**); `2026-10-09..2026-10-31` (**3 бури октября 2026 `Oct 09–11`, `21–23`, `30–31` + спокойные дни между ними**) | Включает ВСЕ ключевые диссертационные события (`eclipse`, `spe`, бури Oct 2026 для прямого сопоставления с Треком 1 и для `T5.4`, а также спокойные дни октября!). Все зазоры `>= 24–48 ч`. |

3. **Проброс `split_kwargs`:**
   - Обновить `scripts/train.py`, `scripts/run_baselines.py` и `scripts/evaluate.py`: читать `split_kwargs = dict(cfg.get("split_kwargs", {}))` из YAML, передавать `**split_kwargs` в `create_splits(...)` и сохранять `split_kwargs` в `config.json` артефакта, чтобы `evaluate.py` в точности воспроизводил разбиение!
   - Обновить `scripts/check_phase2_gate.py`: добавить CLI-флаги `--dataset-sha`, `--dataset-tag`, `--expected-folds` (авто: `1` для `block_temporal`, `4` для `looe_4fold`), чтобы Трек 1 и Трек 2 не конфликтовали.

### 6.4. Оценка скорости `M1`-инференса на большом `test` (~40k мин) и инженерное решение

На `T_test ≈ 40 000 мин` и `N = 49` прямой прогон `M1` выполняет `49 × 40 000 = 1 960 000` инференсов сети:

| Модель | Текущая сложность `M1` на `40k × 49` | Оценка времени (как есть) | Запланированная оптимизация (с сохранением точности) | Целевое время после оптимизации |
|---|---|---|---|---|
| **Фаза 1: `RidgeSchur`** | `49` проходов по уникальным паттернам пропусков (при `> 10k` паттернов — цикл `1.96M` solve) | `~1–25 мин` CPU | **Точная алгебраическая формула LOO (ранг-3):** 1 обращение $Q = (\Sigma_{OO} + \alpha I)^{-1}$ на базовый паттерн даёт точный leave-one-out для всех $j \in O$ сразу: $\hat{x}_j^{\text{LOO}} - x_j = -Q_{jj}^{-1}(Q(x_O - \mu_O))_j$ (**0.0 ошибки**, ~40× ускорение!). | **`< 5 с` CPU** |
| **Фаза 2: `MLP-AE` / `Wide MLP`** | `49 × 40k` проходов (`batch=1024`) | `~6 с` T4 / `~4 мин` CPU | CUDA `autocast(fp16)` в `predict_masked` + `eval_batch_size=2048` + `eval_m1_stride=5` для рутинных абляций (`stride=1` для финалистов). | **`< 2 с` T4 / `< 45 с` CPU** |
| **Фаза 3: `Perceiver` / `CrossAttnVM`** | `49 × 40k` полных 3-слойных Self-Attn (`N=49`) | `~2.2 мин` T4 / **`~75 мин` CPU** | (1) `eval_m1_stride` (дефолт `1` при `T_test <= 15k`, `5` в расширенных конфигах → `8k` равномерных минут = `392k` станция-минут, стат. погрешность RMSE `< 0.05 нТл` из-за `r(5m) ≈ 0.97`; `stride=1` на финалистах и `T5.4`); (2) CUDA `autocast(fp16)` (при `fp32` softmax) + `eval_batch_size=1024`; (3) ленивый генератор `iter_m1(...)` вместо аллокации `192 МБ` масок. | **`~15 с` T4 / `~12 мин` CPU** (`stride=5`); `~1.1 мин` T4 (`stride=1`) |
| **Фаза 4: `Temporal*` (`W=64`)** | `49 × 40k` проходов 9-слойного 1D-CNN + Transformer | **`~20 мин` T4 / `> 8 ч` CPU** | **Точное предвычисление `h_temp = temporal_cnn(X_win)` 1 раз** (CNN работает независимо по станциям → **49× меньше CNN-вычислений**, 0.0 ошибки!) + `eval_m1_stride=5` на отборе + `stride=1` на финалистах/`T5.4`. | **`~25 с` T4** (`stride=5`); `~2 мин` T4 (`stride=1`) |

- **Управление размером `val_outputs.npz`:** в `train.py` и `run_baselines.py` добавить параметр `save_val_outputs: "full" | "compact" | "none"` (при `T_test > 15k` на абляциях — `"compact"` сохраняет только `z_test` / `y_pred_zs` без `24 МБ` тензора `y_pred_m1`; для финалистов Ветки B — `"full"`).
- Параметр `eval_m1_stride` обязательно записывается в `metrics.json["eval_m1_stride"]` и `config.json`.

### 6.5. Обновление `ml_research/scripts/pack_for_cloud.py` и Kaggle-ноутбука

- Добавить CLI-флаг **`--no-dataset`** (и параметр `include_dataset: bool = True` в `build_cloud_bundle`):
  - При `--no-dataset`: в архив `ml_research_code_bundle.zip` (`< 1 МБ`, дефолтный лимит `max_size_mb = 5.0`) пакуются только `geomag_ml/`, `configs/`, `scripts/`, `tests/` (если не `--no-tests`), `pyproject.toml`, `requirements_colab_gpu.txt`, `pytest.ini`, `README.md` и `bundle_manifest.json` (`bundle_mode: "code_only"`, опционально `expected_dataset_name` / `expected_dataset_sha256` при передаче `--dataset-meta`).
  - Тяжёлый `.npz` (`~110–160 МБ`) + `.meta.json` загружаются на Kaggle **однократно** как отдельный приватный Kaggle Dataset (например, `geomag-ml-extended-v1`).
- Обновить `ml_research/notebooks/kaggle_runner.ipynb` (и `colab_runner.ipynb`): поддержать автоматический поиск двух входов в `/kaggle/input/`: (1) `ml_research_code_bundle.zip` (или legacy `ml_research_cloud_bundle.zip`) и (2) `geomag_ml_*.npz` из отдельного датасета (с проверкой SHA-256!).

### 6.6. Контракт автономного CLI-загрузчика сырых данных (`ml_research/scripts/fetch_external_data.py`)

Строго автономный исследовательский скрипт внутри `ml_research/` (никогда не вызывается из `GeoMag Analyzer`!).

1. **Единый список из ровно 49 станций (совместимость `N=49` с `T5.4` и `oct2026_undespiked`):**
   - Читается программно из `data/processed/catalog.sqlite` (`WHERE station_type='magnetometer' ORDER BY iaga_code`) или `ml_research/data_cache/geomag_ml_oct2026_clean_v1.meta.json` (37 Europe + 12 Canada).
2. **Четыре источника данных и протокол докачки:**
   - **INTERMAGNET 1-min:**
     - Основной источник: **BGS GIN Web Service (`IAGA2002`)**: `https://imag-data.bgs.ac.uk/GIN_V1/GINServices?Request=GetData&format=IAGA2002&observatoryIagaCode=<CODE>&publicationState=<best-avail|definitive|quasi-def|provisional|variation>&samplesPerDay=1440&dataStartDate=YYYY-MM-DD&dataDuration=1`. Возвращает нативный `.min` с заголовками и скаляром `F`.
     - Резервный источник: **INTERMAGNET HAPI** (`https://imag-data.bgs.ac.uk/GIN_V1/hapi/data`), с конвертацией ответа в канонический IAGA-2002 `.min` (с сохранением `F` и метаданных из `/hapi/info` + `catalog.sqlite`), чтобы единый `parse_iaga2002_file` парсил оба источника одинаково!
     - Приоритет качества: `d > q > p > v` (`best-avail` либо последовательный перебор `definitive → quasi-def → provisional → variation`); сохранение в `ml_research/data_external/intermagnet/<Region>/<CODE>/<code_lower><YYYYMMDD><q>min.min`.
     - При докачке: существующий валидный файл (проверенный быстрым парсингом заголовка `DATE`) пропускается; флаг `--upgrade-quality` проверяет, не появилось ли более высокое качество (`d > q > p > v`).
     - Ведение журнала `ml_research/data_external/fetch_ledger.json` (статусы `ok`, `not_available_404`, `error`, HTTP-код, качество, SHA-256, timestamp), ограничение потоков `--workers 4`, вежливая пауза `--delay-sec 0.2`, экспоненциальный retry на 429/5xx/timeout, атомарная запись через `.tmp`.
   - **OMNI 1-min HRO:**
     - Загрузка с NASA SPDF HTTPS (`https://spdf.gsfc.nasa.gov/pub/data/omni/high_res_omni/omni_minYYYY.asc` или помесячных/CDAWeb HAPI `OMNI_HRO_1MIN` / `OMNI_HRO2_1MIN` с нарезкой на целевые даты), сохранение в `ml_research/data_external/omni/omni_1min_<window>.asc` (или `.parquet`), полная валидация через `geomag_etl.omni.parse_omni_hro_file` / `parse_omni_any` (проверка заполненности `SYM-H`, `AE/AL/AU`, `Bz_GSM`, `flow_speed`, `Pdyn`).
   - **GFZ Potsdam 3-hour Kp:**
     - Загрузка с `https://kp.gfz.de/app/json/` (или `https://kp.gfz.de/app/files/Kp_ap_since_1932.txt`) → сохранение в `ml_research/data_external/kp/kp_<window>.csv` (`timestamp_utc,kp`), готовый для `parse_kp_csv`.
   - **Oulu Neutron Monitor 1-min:**
     - Загрузка с Sodankylä/Oulu (`https://cosmicrays.oulu.fi/webform/query.cgi` или NMDB NEST `OULU` 1-min) → сохранение в `ml_research/data_external/oulu/OULU_NM_1min_<YYYYMMDD>-<YYYYMMDD>.csv` в нативном формате `geomag_etl.oulu`.
3. **Двухэтапный регламент скачивания (обязательный пилот перед полным прогоном!):**
   - **Этап A — Пилотный прогон (`--preset pilot_nov2025`):**
     - Окно: **`2025-11-05 .. 2025-11-18`** (14 сут.: 4 спокойных дня `Nov 05–08` + сильнейшая буря G4 и **GLE 77 / SPE `2025-11-11`** + восстановление).
     - Объём: `≤ 686` файлов `.min` (`~65 МБ`) + OMNI + Kp + Oulu.
     - Цель пилота: (1) проверить реальные URL/форматы всех 4 источников и качество `d/q/p/v`, (2) прогнать новый `geomag_core.qc` и проверить отсутствие ложных срабатываний на реальной G4-буре, (3) импортировать окно `2025-11-10..2025-11-14` в `GeoMag Analyzer` (`data/custom_episodes/`) как живую проверку работы UI и API без `SOLAR-1`!
   - **Этап B — Полная загрузка (`--preset full_extended`):**
     - Докачка `2026-01-14 .. 2026-01-25` (12 сут., G4 буря января 2026) и `2026-07-01 .. 2026-10-31` (123 сут., непрерывный летне-осенний фон со спокойными днями `Kp ≤ 2`, **полным солнечным затмением `2026-08-12`** и бурями осени).
     - Итог: ~149 сут. (`T ≈ 214 560 мин`, `N = 49`), сборка `ml_research/data_cache/geomag_ml_ext2025_2026_v1.npz` (`~110–160 МБ`) с `recommended_use_doy = True` (`calendar_span_days ≈ 360 >= 60`).

---

## 7. Пошаговый план атомарных задач (`U1.1` – `U5.4`) и Exit Gates

Каждый последующий ИИ-агент берёт **одну атомарную задачу**, проверяет выполнение зависимостей, реализует указанные файлы, прогоняет обязательные автотесты и закрывает Exit Gate.

---

### ЭТАП U1. Единый слой QC и обобщённый ETL в `backend/` *(окно изменений `backend/` открыто)*

#### `U1.1` — Создание `backend/geomag_core/qc.py` (векторизованный чанкованный деспайкер + 3 новых автодетектора)
- **Зависимости:** нет.
- **Создаваемые / изменяемые файлы:**
  - Создать: `backend/geomag_core/qc.py`
  - Изменить: `backend/geomag_core/conventions.py` (делегировать `despike_station_network` в `qc.py`), `backend/geomag_core/__init__.py` (экспорт публичного API QC)
  - Создать: `tests/unit/test_core_qc.py`
- **Требования к реализации:**
  1. Реализовать `despike_station_network`, `despike_station_network_chunked` (7д чанки + 6ч перекрытие + векторизованный предфильтр), `detect_instrumental_plateaus` (Канал A `|Δ(‖XYZ‖−F)|` + Канал B кросс-станционная невязка с поясной/дистанционной адаптацией), `detect_flatlines`, `detect_baseline_steps` (посуточные ночные MLT-медианы минус медианный сдвиг соседей), `run_network_qc`, `QCReport`, `QCInterval`, `BaselineStepEvent` строго по §3.
  2. Гарантировать побитовый паритет `despike_station_network` на всех 4 эпизодах `GeoMag_Storms_Dataset_Oct-2026` (ровно 10 спайков).
- **Обязательные автотесты (`pytest`):**
  - Паритет `despike_station_network_chunked` vs `despike_station_network` на коротком ряду; скорость на синтетическом `T=150_000, N=10` `< 5 с` и стабильность MAD на 90% спокойном + 10% штормовом ряду.
  - Детектор плато ловит: (a) синтетическое 60-мин плато с отклонением `‖XYZ‖−F = 80 нТл`, (b) 10-мин локальный сбой на станции без `F` (`f=None`) по соседям, и **НЕ** срабатывает на синхронном буревом SC `+250 нТл` и на авроральной суббуре с согласованными соседями; плюс интеграционная проверка на реальных сырых файлах октября 2026: автоматически детектируются все 5 известных окон (`VAL`, `OTT`, `MEA`, `IZN×2`) при FPR `< 0.1%`.
  - Детектор flatline ловит 15-мин 3-осевое и 30-мин 1-осевое залипание, не срабатывает на нормальных данных.
  - Детектор ступенек базы ловит скачок `+40 нТл` внутри непрерывного 10-суточного ряда на 1 станции (имитация `LON`/`SFS`), и **НЕ** срабатывает на глобальном `Dst = -120 нТл` по всей сети!
- **Exit Gate:**
  - `.venv\Scripts\pytest.exe tests/unit/test_core_qc.py tests/unit/test_core_conventions_and_edge_cases.py tests/unit/test_etl_intermagnet.py` → `100% pass`.

#### `U1.2` — Обобщение `backend/geomag_etl/` и дедупликация `d > q > p > v`
- **Зависимости:** `U1.1`.
- **Создаваемые / изменяемые файлы:**
  - Создать: `backend/geomag_etl/episodes.py`
  - Изменить: `backend/geomag_etl/config.py`, `intermagnet.py`, `omni.py`, `oulu.py`, `solar_wind.py`
  - Создать: `tests/unit/test_etl_generalized.py`
- **Требования к реализации:**
  1. Исправить баг перезаписи `v` поверх `d` через `deduplicate_iaga_records` (`d > q > p > v`, затем `valid_vector_count`).
  2. Добавить `infer_station_region` и безопасный regex-разбор `quality_code` в `intermagnet.py`.
  3. Выделить `group_dates_into_episode_specs`, `parse_omni_any`, `parse_oulu_csv`, `normalize_oulu_for_episode`, параметризовать `parse_omni_hro_file(..., date_to_episode_fn=...)` и `build_episode_minute_grid(episodes=EPISODES)`.
  4. **НЕ трогать `data/processed/`**; проверить, что прогон `build_all(..., processed_dir=tmp_path)` на `GeoMag_Storms_Dataset_Oct-2026` воспроизводит эталонную схему и метрики 1-в-1.
- **Обязательные автотесты (`pytest`):**
  - Дедупликация `(BEL, 2026-10-04)` при одновременном наличии `dmin`, `qmin`, `pmin`, `vmin` выбирает строго `d`, а при `q` и `v` — строго `q` (независимо от порядка файлов!).
  - Парсинг плоской папки `.min` без вложенности `<Region>/<Station>/` корректно выводит `region` (`Europe` / `Canada` / `Other`).
  - `parse_omni_hro_file(..., date_to_episode_fn=None)` и `parse_oulu_csv` корректно работают на произвольных датах (например, `2025-11-11`).
  - Группировка смежных дат с разрывом (`Nov 10–12` + `Nov 16–17`) образует ровно 2 `EpisodeSpec`.
- **Exit Gate:**
  - `.venv\Scripts\pytest.exe tests/unit/test_etl_generalized.py tests/unit/test_etl_intermagnet.py tests/unit/test_etl_manifest.py tests/unit/test_etl_omni_oulu.py tests/unit/test_etl_solar_wind.py` → `100% pass`.

#### `U1.3` — CLI и библиотечный импортёр кастомных эпизодов `backend/geomag_etl/import_episode.py`
- **Зависимости:** `U1.1`, `U1.2`.
- **Создаваемые / изменяемые файлы:**
  - Создать: `backend/geomag_etl/import_episode.py`
  - Дополнить: `tests/unit/test_etl_generalized.py`
- **Требования к реализации:**
  1. Реализовать `import_custom_episode(...)` и CLI `python -m geomag_etl.import_episode` строго по контракту §4.2.
  2. Поддержать все комбинации входов: (а) только `.min`, (б) `.min` + `OMNI`, (в) `.min` + `OMNI` + `OULU`, (г) `.min` + `SOLAR-1` + `OMNI` + `OULU`.
  3. Записать атомарно в `out_root/<episode_id>/`: `geomag.parquet`, `qc_report.json`, `episode_manifest.json` (с `content_sha256` и `qc_summary`), и опциональные `omni_bsn_1min.parquet` / `oulu_nm_1min.parquet` / `solar1_l1_1min.parquet`.
  4. Валидировать `episode_id` regex (`^[a-z0-9][a-z0-9_-]{1,63}$`), защиту от перезаписи без `--overwrite`, защиту от коллизии с эталонными ID и лимит `max_days` (дефолт `31` для UI, отключаемый в CLI `--max-days`).
- **Обязательные автотесты (`pytest`):**
  - Сквозной импорт синтетического 2-суточного эпизода (только `.min`, и `.min + OMNI + OULU`) с инъекцией 1-мин спайка, 20-мин flatline и дубликата `d`/`v` → проверка `geomag.parquet`, `episode_manifest.json`, `qc_report.json`, `content_sha256`, отклонения небезопасного `episode_id="../evil"` и повторного импорта без `overwrite=True`.
- **Exit Gate:**
  - `.venv\Scripts\pytest.exe tests/unit/test_etl_generalized.py` → `100% pass`.

---

### ЭТАП U2. Обобщение `backend/geomag_api/`, кэша, воркеров и упаковки Windows

#### `U2.1` — `DataStore` (объединение `processed` + `custom_episodes`, опциональные `SOLAR-1`/`OULU`, `reload()`) и `config.py`
- **Зависимости:** `U1.3`.
- **Изменяемые / создаваемые файлы:**
  - Изменить: `backend/geomag_api/config.py`, `data_store.py`, `schemas.py`, `routes_timeseries.py`, `main.py`
  - Изменить: `tests/integration/conftest.py` (изолировать `custom_episodes_dir=tmp_path / "custom_episodes"`)
  - Создать: `tests/integration/test_custom_episodes_api.py` (часть 1)
- **Требования к реализации:**
  1. Добавить `custom_episodes_dir` и `resolve_default_custom_episodes_dir` в `ApiSettings` (dev / portable / Program Files fallback + `GEOMAG_CUSTOM_EPISODES_DIR`).
  2. Обновить `DataStore(processed_dir, custom_episodes_dir=None)`: слияние `data/processed/` и `data/custom_episodes/`, опциональные `load_solar1` и `load_oulu` (`available=False` без 422!), `load_omni` для кастомных эпизодов, `resolve_geomag_parquet_path`, `get_episode_content_sha256`, потокобезопасный `reload()`.
  3. Обновить `Solar1Series` (`available: bool = True`), `OuluSeries` (`warning: str | None = None`), `EpisodeInfo` (`solar1_available`, `oulu_available`, `source`, `qc_summary`) и `_build_space_weather_response`.
- **Обязательные автотесты (`pytest`):**
  - Все существующие тесты `tests/unit/test_api_config_and_workers.py` и `tests/integration/test_api_catalog_and_timeseries.py` проходят на 100%.
  - Новый тест: `GET /api/timeseries/space-weather` на кастомном эпизоде без `SOLAR-1` и без `OULU` возвращает **HTTP 200** с `solar1.available == False`, `oulu.available == False`, `omni.available == True/False` (никаких 422!).
  - Тест frozen-путей: `custom_episodes_dir` резолвится в `<app_dir>/data/custom_episodes` при `portable.mode` и в `user_data_dir/custom_episodes` при read-only `<app_dir>`.
- **Exit Gate:**
  - `.venv\Scripts\pytest.exe tests/unit/test_api_config_and_workers.py tests/integration/test_api_catalog_and_timeseries.py tests/integration/test_custom_episodes_api.py` → `100% pass`.

#### `U2.2` — Эндпоинты `POST /api/episodes/import`, `DELETE /api/episodes/{id}`, `workers.py`, `cache.py` и `packaging/`
- **Зависимости:** `U2.1`.
- **Создаваемые / изменяемые файлы:**
  - Создать: `backend/geomag_api/routes_episodes.py`
  - Изменить: `backend/geomag_api/main.py`, `cache.py`, `jobs.py`, `workers.py`, `routes_cross.py`, `routes_jobs.py`
  - Изменить: `backend/pyproject.toml` (добавить `python-multipart>=0.0.9`), `packaging/geomag_analyzer.spec` (добавить `collect_submodules("geomag_etl")`, `"multipart"`, `"python_multipart"`)
  - Дополнить: `tests/integration/test_custom_episodes_api.py`
- **Требования к реализации:**
  1. `POST /api/episodes/import` (`request.form(max_files=2500, max_fields=2500)`, санирование имён файлов, лимит `≤ 250 МБ`, `≤ 31` сут., исполнение в worker-потоке, `store.reload()`).
  2. `DELETE /api/episodes/{episode_id}` (`403` для built-in, `409` при активной WTC-задаче, удаление директории, `cache.invalidate_episode(episode_id)`, `store.reload()`).
  3. `GET /api/episodes/{episode_id}/qc`.
  4. `workers.py` + `routes_jobs.py`: передача `geomag_parquet_path` для работы Tier 3 XWT/WTC на кастомных эпизодах (с сохранением изоляции воркера от `fastapi`!).
  5. `routes_cross.py` + `routes_jobs.py`: добавление `episode_sha256` в `qc_params` строго для `source == "custom"` (для built-in ключи кэша неизменны!).
- **Обязательные автотесты (`pytest`):**
  - Полный E2E-цикл через `TestClient`: `POST /api/episodes/import` (multipart `.min` + новая станция `TST` + `OMNI`) → `/api/catalog` видит новый эпизод и `TST` → `/api/timeseries/geomag`, `/api/timeseries/space-weather`, `/api/polarization`, `/api/cross/welch/pair`, **Tier 3 `POST /api/jobs/wtc`** отрабатывают на кастомном эпизоде → повторный импорт с `--overwrite` меняет `cache_key` (не отдаёт старый кэш!) → `DELETE /api/episodes/storm_20261009_11` возвращает `403` → `DELETE /api/episodes/<custom_id>` удаляет эпизод, очищает `user_cache`, и `/api/catalog` возвращается к 4 эпизодам / 50 станциям!
  - `test_importing_workers_isolates_main_fastapi_and_has_no_numba` по-прежнему `100% pass`.
- **Exit Gate:**
  - `.venv\Scripts\pytest.exe tests/` → **100% pass всех unit + integration + verification тестов**.

---

### ЭТАП U3. Прагматичный офлайн-UI в `frontend/` и **Gate обратной заморозки `backend/`**

#### `U3.1` — Безопасный рендер без `SOLAR-1`/`OULU`, снятие хардкода и офлайн-модалка `ImportEpisodeModal`
- **Зависимости:** `U2.2`.
- **Создаваемые / изменяемые файлы:**
  - Изменить: `frontend/src/api/types.ts`, `frontend/src/api/client.ts`, `frontend/src/store/analysisReducer.ts`, `frontend/src/store/AnalysisContext.tsx`, `frontend/src/components/SyncedCharts/SpaceWeatherPanel.tsx`, `frontend/src/components/Layout/ControlSidebar.tsx`, `frontend/src/utils/mapProjection.ts`, `frontend/src/components/StationMap/StationMapPanel.tsx`
  - Создать: `frontend/src/components/Layout/ImportEpisodeModal.tsx`
  - Создать: `frontend/src/components/__tests__/importAndOptionalSw.test.tsx`
- **Требования к реализации:**
  1. Безопасный `SpaceWeatherPanel`: при `solar1.available == false` и `omni.available == true` показывает `OMNI` IMF/plasma на панелях 0–1; при отсутствии всех 3 вспомогательных рядов показывает чистую офлайн-заглушку; CSV-экспорт устойчив к отсутствию `SOLAR-1`/`OULU`.
  2. `ControlSidebar`: динамический `<optgroup label="Other">`, отключение контролов `SOLAR-1 Shift` при отсутствии `SOLAR-1`, кнопки `+ Import` и `Delete` (только для `source === "custom"`).
  3. `ImportEpisodeModal`: 100% офлайн-выбор локальных `.min` (папка/файлы) + опциональных `OMNI`/`OULU`/`SOLAR-1`, автоподстановка `episode_id`, отображение QC-сводки, переход к импортированному эпизоду через `refreshCatalog(ep.episode_id)`.
  4. `mapProjection.ts` / `StationMapPanel.tsx`: убрать захардкоженные `"All 49 (153°)"`, `"Europe (37)"`, `"Canada (12)"`.
- **Обязательные автотесты (`vitest` + `tsc` + `vite build`):**
  - Новые тесты `importAndOptionalSw.test.tsx`: рендер `SpaceWeatherPanel` (а) с OMNI без SOLAR-1, (б) без всех 3 источников; рендер `ControlSidebar` со станцией региона `"Other"` и кнопкой `Delete` только для `source="custom"`; отправка `FormData` в `ImportEpisodeModal` и рендер QC-сводки.
  - Все существующие тесты `vitest` (`stationMap.test.tsx`, `chartLifecycle.test.tsx`, `analysisReducer.test.ts`, `client.test.ts`, `utils/__tests__/*`) проходят без ослабления.
- **Exit Gate U3 (🔒 GATE ПОВТОРНОЙ ЗАМОРОЗКИ `backend/`, `frontend/`, `tests/`, `data/processed/`):**
  1. `cd frontend && npm run test && npx tsc --noEmit && npm run build` → `0 errors, 100% pass`.
  2. `.venv\Scripts\pytest.exe tests/` → `100% pass`.
  3. Проверка неизменности эталона: контрольные суммы SHA-256 всех 8 файлов `data/processed/` и `GeoMag_Storms_Dataset_Oct-2026/` совпадают с исходными.
  4. *(Рекомендуемая проверка упаковки)* `packaging/build_windows.py` собирает портативный дистрибутив без ошибок импорта `geomag_etl` / `multipart` (и без включения `data/custom_episodes/`).
  5. **После закрытия U3: `backend/`, `frontend/`, `tests/`, `data/processed/` СНОВА ЗАМОРОЖЕНЫ (read-only) для всех последующих ML-задач!**

---

### ЭТАП U4. Интеграция единого QC/ETL, `preprocessing`, `splits`, ускорение `M1` и `--no-dataset` в `ml_research/`

#### `U4.1` — Рефакторинг `core_bridge.py` и `ingest_extended.py` на общий `geomag_core.qc` / `geomag_etl`
- **Зависимости:** `U3` (закрыт).
- **Изменяемые файлы (строго внутри `ml_research/`):**
  - `ml_research/geomag_ml/core_bridge.py`
  - `ml_research/geomag_ml/data/ingest_extended.py`
  - `ml_research/configs/dataset_extended_template.yaml`
  - `ml_research/tests/test_env_and_bridge.py`, `ml_research/tests/test_dataset_contract.py`
- **Требования к реализации:**
  1. Добавить `import_qc()` и новые ETL-функции в `core_bridge.py`.
  2. Перевести `ingest_extended.py` на `deduplicate_iaga_records` (`d > q > p > v`), сохранение скаляра `F` в памяти, прогон `run_network_qc` на новых сегментах (чанкованный деспайкер + плато + flatline + посуточные ступеньки базы), запись `"auto_qc"` в `.meta.json`, поддержку сырых Oulu CSV, `station_whitelist="from_base"` и исправление бага перезаписи `base_npz` (`base_overlap_policy="keep_base"`).
- **Обязательные автотесты (`pytest` в `.venv_ml`):**
  - **Регрессионный тест бага перезаписи `base_npz`:** внешний сырой `.min` файл с `+900 нТл` спайком на дату, уже очищенную в `base_npz`, при `base_overlap_policy="keep_base"` **НЕ** перезаписывает `X_raw` из `base_npz`!
  - Тест деспайкинга и автодетектора плато/flatline/ступенек в `build_extended_dataset` на синтетических внешних `.min` (проверка `M_despiked`, `M_qc_clean` и `.meta.json["auto_qc"]`).
  - Тест дедупликации `d > v` и парсинга нативного Oulu CSV.
- **Exit Gate:**
  - `.venv_ml\Scripts\pytest.exe -c ml_research\pytest.ini ml_research\tests\test_env_and_bridge.py ml_research\tests\test_dataset_contract.py` → `100% pass`.

#### `U4.2` — Доработка `preprocessing.py` (безбазисные + `piecewise_local_quiet`) и `splits.py` (явные диапазоны + баланс бурь/фона)
- **Зависимости:** `U4.1`.
- **Изменяемые файлы (строго внутри `ml_research/`):**
  - `ml_research/geomag_ml/data/preprocessing.py`
  - `ml_research/geomag_ml/data/splits.py`
  - `ml_research/scripts/train.py`, `ml_research/scripts/run_baselines.py`, `ml_research/scripts/evaluate.py`, `ml_research/scripts/check_phase2_gate.py`
  - `ml_research/tests/test_preprocessing_and_splits.py`
- **Требования к реализации:**
  1. В `BaselineEstimator`: отключить линейный вековой тренд при `station_has_baseline[i] == False` (`GCK`, `NCK`); реализовать `secular_mode="piecewise_local_quiet"` по §6.2 (с 0% утечки `test` и точной сериализацией в `scaler.json`).
  2. В `build_block_temporal_split`: поддержать `split_ranges` (явные диапазоны дат), `require_storm_and_quiet_in_all=True`, принудительное закрепление `eclipse`/`spe` в `test` с очисткой `±purge_gap_min` вокруг них, и проброс `split_kwargs` через `train.py` / `run_baselines.py` / `evaluate.py`.
  3. В `check_phase2_gate.py`: добавить фильтры `--dataset-sha` / `--dataset-tag` / `--expected-folds` для сосуществования Трека 1 и Трека 2.
- **Обязательные автотесты (`pytest` в `.venv_ml`):**
  - Тест на 200-суточном синтетическом ряде с `GCK` (`has_baseline=False`): `secular_slope_nT_per_day_[gck] == 0.0`.
  - Тест `piecewise_local_quiet` на 2 разнесённых блоках (`Nov 2025` со сдвигом `+60 нТл` и `Jul–Oct 2026`, в каждом спокойный префикс в `train_idx`, буря в `test_idx`): `B0` в `Nov 2025` восстанавливается с ошибкой `< 2 нТл`, буревой `Dst = -100 нТл` сохраняется, а возмущение `test_idx` на `+5000 нТл` даёт `0.0` изменения параметров `fit()`.
  - Тест `build_block_temporal_split` с `split_ranges` и `require_storm_and_quiet_in_all=True`: чисто спокойный `val` бросает `ValueError`; сбалансированный `train/val/test` с `eclipse`/`spe` проходит все проверки зазора `>= 86400 с`.
- **Exit Gate:**
  - `.venv_ml\Scripts\pytest.exe -c ml_research\pytest.ini ml_research\tests\test_preprocessing_and_splits.py` → `100% pass`.

#### `U4.3` — Оптимизация `M1`-инференса на `40k` минутах и `--no-dataset` в `pack_for_cloud.py`
- **Зависимости:** `U4.2`.
- **Изменяемые файлы (строго внутри `ml_research/`):**
  - `ml_research/geomag_ml/data/masks.py` (ленивый `iter_m1`)
  - `ml_research/geomag_ml/models/baselines.py` (точная формула ранга-3 LOO для `RidgeSchur` M1)
  - `ml_research/geomag_ml/models/mlp_ae.py`, `mlp_vm.py`, `perceiver_ae.py`, `cross_attn_vm.py` (опциональный CUDA AMP в `predict_masked`, `eval_batch_size`)
  - `ml_research/geomag_ml/eval/evaluator.py` (`eval_m1_stride`, `save_val_outputs`)
  - `ml_research/scripts/pack_for_cloud.py`, `ml_research/notebooks/kaggle_runner.ipynb`, `ml_research/notebooks/colab_runner.ipynb`
  - `ml_research/tests/test_baselines.py`, `ml_research/tests/test_masks_and_metrics.py`, `ml_research/tests/test_phase3_transformers.py`
- **Требования к реализации:**
  1. Реализовать точную алгебраическую формулу LOO для `RidgeSchurBaseline` на `M1` и подтвердить численное совпадение с постанционным `predict_masked` до `< 1e-6`.
  2. Поддержать `eval_m1_stride` (дефолт `1`!) и `save_val_outputs` (`"full" | "compact" | "none"`) в `evaluator.py`, `train.py`, `run_baselines.py`, `evaluate.py`.
  3. Добавить `--no-dataset` в `pack_for_cloud.py` (`< 1 МБ` code bundle) и 2-входовую загрузку в `kaggle_runner.ipynb` (код-бандл + отдельный Kaggle Dataset `.npz`).
- **Обязательные автотесты (`pytest` в `.venv_ml`):**
  - Паритет быстрого `RidgeSchur` M1 LOO с классическим постанционным `predict_masked` (`max_abs_diff < 1e-5` на синтетическом датасете с реальными пропусками).
  - Тест `eval_m1_stride=1` vs `eval_m1_stride=5` (запись поля `eval_m1_stride` в `metrics.json`, корректность `n_points`).
  - Тест `build_cloud_bundle(..., include_dataset=False)`: создаёт zip `< 2 МБ` без `.npz`, с валидным `bundle_manifest.json` (`bundle_mode == "code_only"`).
- **Exit Gate:**
  - `.venv_ml\Scripts\pytest.exe -c ml_research\pytest.ini ml_research\tests` → **100% pass всех тестов `ml_research/`**.

---

### ЭТАП U5. Автономный загрузчик, пилот (`Nov 2025`), сборка расширенного датасета и облачная упаковка

#### `U5.1` — Автономный CLI-загрузчик `ml_research/scripts/fetch_external_data.py`
- **Зависимости:** `U4.1`.
- **Создаваемые файлы (строго внутри `ml_research/`):**
  - `ml_research/scripts/fetch_external_data.py`
  - `ml_research/tests/test_fetch_external_data.py` (офлайн-тесты с моками HTTP!)
- **Требования к реализации:**
  1. Реализовать загрузчик по контракту §6.6: чтение ровно 49 станций из каталога, INTERMAGNET GIN IAGA-2002 (приоритет `d > q > p > v`) + HAPI-фолбэк, OMNI 1-min HRO, GFZ 3h Kp, Oulu NM 1-min.
  2. Реализовать докачку по `fetch_ledger.json`, retry/backoff, атомарную запись `.tmp`, пресеты `--preset pilot_nov2025` и `--preset full_extended`, флаг `--dry-run`, `--upgrade-quality`.
  3. Скрипт не использует сторонних тяжелых зависимостей (только `urllib`/`httpx`/`requests`, `pandas`, `numpy`, доступные в `.venv_ml`).
- **Обязательные автотесты (`pytest`, 100% офлайн на моках):**
  - Выбор ровно 49 станций из каталога; приоритизация `d > q > p > v` и пропуск уже скачанных файлов; корректная конвертация HAPI CSV → IAGA-2002 `.min` (проходит `parse_iaga2002_file`!); парсинг мок-ответа GFZ Kp и Oulu NM; корректная запись и чтение `fetch_ledger.json`.
- **Exit Gate:**
  - `.venv_ml\Scripts\pytest.exe -c ml_research\pytest.ini ml_research\tests\test_fetch_external_data.py` → `100% pass`.

#### `U5.2` — Пилотный прогон загрузки (`2025-11-05 .. 2025-11-18`, G4 + GLE 77) и сквозная проверка в `GeoMag Analyzer` и `ml_research`
- **Зависимости:** `U3`, `U4.3`, `U5.1`.
- **Выполняемые команды и проверки:**
  1. Запустить пилот:
     ```powershell
     .venv_ml\Scripts\python.exe ml_research/scripts/fetch_external_data.py --preset pilot_nov2025
     ```
  2. Проверить покрытие 49 станций, распределение кодов качества `d/q/p/v`, наличие `SYM-H` и `AE` в OMNI, наличие `Kp` и `OULU` GLE 77 пика `2025-11-11`.
  3. Проверить работу `geomag_core.qc` на реальных пилотных данных (убедиться, что реальная G4-буря `2025-11-11..12` НЕ режется деспайкером/детектором плато, а реальные сбои/flatline ловятся).
  4. Выполнить живой тест импорта `2025-11-10..2025-11-14` в `GeoMag Analyzer` через `python -m geomag_etl.import_episode` (в `data/custom_episodes/`) или UI-модалку, открыть в браузере и подтвердить: отсутствие 422 без `SOLAR-1`, корректную отрисовку `OMNI` + `OULU`, работу `Stokes` и `WTC` на кастомном эпизоде, и корректное удаление/очистку.
- **Exit Gate:**
  - Пилотный датасет `geomag_ml_pilot_nov2025_v1.npz` собирается без ошибок, проходит `validate_dataset_arrays`, и `GeoMag Analyzer` корректно отображает кастомный эпизод без `SOLAR-1`.

#### `U5.3` — Полная загрузка расширенных окон (`~149 сут.`) и сборка `geomag_ml_ext2025_2026_v1.npz`
- **Зависимости:** `U5.2`.
- **Создаваемые файлы (конфиги в `ml_research/configs/`):**
  - `ml_research/configs/events_ext2025_2026.yaml` (точные интервалы `quiet_kp_le2`, `storm`, **полного солнечного затмения `2026-08-12`** с движущейся трассой `track`, и **SPE/GLE 77 `2025-11-11`**)
  - `ml_research/configs/dataset_ext2025_2026.yaml` (`mode: extended`, `base_npz: geomag_ml_oct2026_clean_v1.npz`, `base_overlap_policy: keep_base`, `station_whitelist: from_base`)
- **Выполняемые действия:**
  1. Запустить `.venv_ml\Scripts\python.exe ml_research/scripts/fetch_external_data.py --preset full_extended` (докачка `2026-01-14..25` и `2026-07-01..2026-10-31`).
  2. Собрать `ml_research/data_cache/geomag_ml_ext2025_2026_v1.npz` и проинспектировать `.meta.json["auto_qc"]` (ручная верификация самых крупных найденных плато и ступенек базы; при необходимости добавить подтверждённые точечные правки в `qc_exclusions`).
  3. Проверить инварианты расширенного `.npz`: `N == 49`, `station_codes` побитово совпадают с `oct2026_clean_v1`, 10 дней октября 2026 не перезаписаны сырыми файлами, `recommended_use_doy == True`, сбалансированное покрытие спокойных дней (`Kp <= 2`) и бурь во всех 3 сплитах `train/val/test`, `eclipse` и `spe` строго в `test`.
- **Exit Gate:**
  - Валидный `ml_research/data_cache/geomag_ml_ext2025_2026_v1.npz` (`validate_dataset_arrays` pass) + отчёт статистики покрытия и `auto_qc` в `.meta.json`.

#### `U5.4` — Конфиги расширенного трека (Фазы 1–4) и 2-архивная упаковка для Kaggle T4
- **Зависимости:** `U5.3`.
- **Создаваемые файлы:**
  - `ml_research/configs/extended/` (или префикс `ext_`): `ext_phase1_baselines.yaml`, `ext_phase2_branch_a_mlp.yaml`, `ext_phase2_branch_b_mlp.yaml`, `ext_phase3_branch_a_perceiver.yaml`, `ext_phase3_branch_b_cross_attn.yaml` (все с `split_protocol: block_temporal`, явными `split_ranges`, `baseline_mode: target_kp_quiet_night`, `secular_mode: piecewise_local_quiet`, `use_doy: true`, `eval_m1_stride: 5`, `out_dir: ml_research/artifacts_extended`).
- **Выполняемые действия:**
  1. Прогнать локально Фазу 1 (`run_baselines.py --config ml_research/configs/ext_phase1_baselines.yaml`) и `--smoke` для Фаз 2–3 на расширенном датасете.
  2. Собрать лёгкий архив кода:
     ```powershell
     .venv_ml\Scripts\python.exe ml_research/scripts/pack_for_cloud.py `
       --no-dataset `
       --dataset-meta ml_research/data_cache/geomag_ml_ext2025_2026_v1.meta.json `
       --out ml_research/data_cache/ml_research_code_bundle.zip
     ```
- **Exit Gate:**
  - `ml_research_code_bundle.zip` `< 1 МБ`; Фаза 1 на расширенном датасете отработала локально на CPU без ошибок и с конечными метриками на всех режимах `M1–M4` + `zero_shot`; `--smoke` Фаз 2–3 прошёл локально.

---

## 8. Матрица рисков и инженерные меры защиты (`DR1` – `DR12`)

| № | Риск / обнаруженное противоречие | Тяжесть | Конкретная мера защиты в коде | Gate / тест |
|---|---|---|---|---|
| **DR1** | **Случайное изменение эталона `data/processed/`** или деградация регрессионных тестов `GeoMag Analyzer`. | Критическая | Запрет на запись в `data/processed/`; отдельный каталог `data/custom_episodes/`; проверка SHA-256 всех 8 файлов `data/processed/` в Gate `U3`; повторная заморозка `backend/` после `U3`. | Gate `U3`, `tests/unit/test_etl_*.py` |
| **DR2** | **Устаревший `user_cache/` после переимпорта кастомного эпизода** с тем же `episode_id`. | Высокая | Включение `episode_sha256` в `qc_params` ключей Phase 1 и WTC строго для `source == "custom"` + `CacheManager.invalidate_episode(episode_id)` при удалении/перезаписи. Ключи built-in не меняются! | `U2.2` (`test_custom_episodes_api.py`) |
| **DR3** | **Падение Tier 3 WTC-воркера на кастомном эпизоде** (`workers.py:54` ищет только в `processed_dir/geomag/`). | Критическая | Передача явного `geomag_parquet_path` из `store.resolve_geomag_parquet_path(episode_id)` в `worker_params` без импорта `FastAPI` в воркере. | `U2.2` (E2E WTC на custom-эпизоде + тест изоляции воркера) |
| **DR4** | **Поломка интеграционных тестов `tests/integration/`** из-за реально импортированных пользователем файлов в `data/custom_episodes/`. | Критическая | `tests/integration/conftest.py::make_test_client` всегда изолирует `custom_episodes_dir = tmp_path / "custom_episodes"`. | `U2.1` (`tests/integration/`) |
| **DR5** | **Краш портативной сборки Windows `.exe`** из-за отсутствия `geomag_etl` и `python-multipart` в PyInstaller `hiddenimports` или read-only `Program Files`. | Критическая | Добавить `collect_submodules("geomag_etl")`, `"multipart"`, `"python_multipart"` в `geomag_analyzer.spec` + `python-multipart` в `backend/pyproject.toml` + fallback `custom_episodes_dir` в `user_data_dir` при read-only `<app_dir>`. | `U2.1`, `U2.2`, Gate `U3` |
| **DR6** | **Перезапись `d` файлом `v` при дедупликации** (`sorted` в `intermagnet.py`) и **перезапись очищенного `base_npz` сырыми `.min`** (`ingest_extended.py:521`). | Критическая | Явный ранг `QUALITY_PRIORITY = {d:4, q:3, p:2, v:1}` и `base_overlap_policy = "keep_base"` (только заполнение пропусков `(~valid_ep) & chunk_valid`). | `U1.2`, `U4.1` |
| **DR7** | **Ложные срабатывания автодетектора плато / ступенек базы на реальных G4-бурях (`Dst = -250 нТл`) и авроральных суббурях.** | Высокая | (1) Канал A по `|Δ(‖XYZ‖−F)|` физически инвариантен к геомагнитным бурям; (2) Канал B и детектор ступенек вычитают медиану соседей того же пояса и требуют согласия соседей (`spread <= 0.30 * resid`); (3) повышенный порог в авроральной зоне / при `d_NN > 600 км`; (4) обязательная калибровка на Oct 2026 и пилоте `Nov 2025` G4! | `U1.1`, `U5.2` |
| **DR8** | **Линейная экстраполяция векового хода на безбазисных (`GCK`/`NCK`) или через 8-месячный разрыв `Nov 2025 ↔ Jul 2026`.** | Высокая | Отключение линейного тренда при `has_baseline == False`; режим `piecewise_local_quiet` с локальными `train`-якорями спокойных ночей (`Kp ≤ 2`) в каждом временном блоке (`Nov 2025`, `Jan 2026`, `Jul–Oct 2026`). | `U4.2` |
| **DR9** | **Чисто спокойный `val` в `block_temporal`** или утечка `eclipse`/`spe` в `train`/`val`. | Высокая | Явные `split_ranges` + `require_storm_and_quiet_in_all=True` + жёсткое закрепление `eclipse` (`2026-08-12`) и `spe` (`2025-11-11`) в `test` с буфером `>= 24 ч`. | `U4.2` |
| **DR10** | **Неприемлемо медленный `M1`-инференс** (`49 × 40k = 1.96M` проходов) и раздувание `val_outputs.npz`. | Высокая | Точная формула ранга-3 LOO для `RidgeSchur` (40×), предвычисление `h_temp` в Фазе 4 (49×), `eval_m1_stride=5` на отборе (`stride=1` на финалистах/`T5.4`), CUDA AMP и `save_val_outputs="compact"`. | `U4.3` |
| **DR11** | **Неполнота `OMNI` / `SYM-H` на самых свежих месяцах `2026-09..10` или лимиты серверов INTERMAGNET/Oulu.** | Средняя | Пилотный прогон `pilot_nov2025` до полного скачивания; HAPI-фолбэк для INTERMAGNET; GFZ `Kp` как всегда актуальный независимый источник `Kp ≤ 2`; `fetch_ledger.json` с докачкой и вежливым rate-limiting. | `U5.1`, `U5.2` |
| **DR12** | **Конфликт артефактов Трека 1 (`oct2026`) и Трека 2 (`extended`) в `check_phase2_gate.py` / `aggregate_benchmarks.py`.** | Средняя | Раздельные директории вывода (`artifacts/` vs `artifacts_extended/`) + явные фильтры `--dataset-sha` / `--dataset-tag` / `--expected-folds` в скриптах агрегации. | `U4.2`, `U5.4` |

---

### Краткая карта порядка исполнения

1. **Окно апгрейда `backend/` + `frontend/`:** `U1.1 → U1.2 → U1.3 → U2.1 → U2.2 → U3.1` → **🔒 Закрытие Gate U3 и повторная заморозка `backend/`, `frontend/`, `tests/`, `data/processed/`**.
2. **Обновление `ml_research/` (локально CPU):** `U4.1 → U4.2 → U4.3` *(Единый QC, `piecewise_local_quiet`, сбалансированный `block_temporal`, быстрый `M1`, `--no-dataset`)*.
3. **Загрузка данных и сборка (локально):** `U5.1` → **`U5.2` (обязательный пилот `2025-11-05..18` + тест в `GeoMag Analyzer`)** → `U5.3` (полный датасет ~149 сут.) → `U5.4` (Фаза 1 локально + `< 1 МБ` код-архив для Kaggle T4).
4. **Далее по `docs/ML_EXECUTION_PLAN.md` (§10):** обучение Фаз 2–4 на Kaggle T4 на расширенном датасете (`Трек 2`) и выполнение Фаз 5–6 локально.
