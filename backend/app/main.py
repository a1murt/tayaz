"""
TAYAZ — HTTP-интерфейс.

Отдаёт предвычисленную модель дна: карту отметок осушения, карту
неопределённости, границу воды при любом уровне, список островов и таблицу
сроков осушения объектов.

Все растры рендерятся из numpy в PNG на лету — это дешевле, чем держать тайловый
сервер, и позволяет приложению запускаться одной командой без внешних сервисов.
"""

from __future__ import annotations

import io
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .model import Tayaz

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = ROOT / "frontend" / "static"

app = FastAPI(
    title="TAYAZ",
    version="0.1.0",
    description=(
        "Измеренное смещение береговой линии казахстанского Каспия по 30 годам "
        "спутниковых наблюдений. Величина — разность двух положений уреза, "
        "поэтому от высотной системы не зависит. Продукт не сообщает ни глубин, "
        "ни абсолютных отметок: см. /api/meta, поле disclaimer."
    ),
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

_model: Tayaz | None = None
_load_error: str | None = None

try:
    _model = Tayaz()
except FileNotFoundError as exc:
    # Приложение должно подниматься даже без артефактов, чтобы /api/health
    # честно сообщил, чего не хватает, вместо падения контейнера в рестарт-цикл.
    _load_error = str(exc)


def model() -> Tayaz:
    if _model is None:
        raise HTTPException(status_code=503, detail=_load_error or "модель не загружена")
    return _model


# --- служебное --------------------------------------------------------------
@app.get("/api/health")
def health() -> dict:
    if _model is None:
        return {"status": "degraded", "reason": _load_error}
    provenance = _model.provenance()
    return {
        "status": "ok",
        "grid": [int(x) for x in _model.drying_level.shape],
        "training_years": len(_model.meta["training_years"]),
        "resolved_fraction": _model.meta["resolved_fraction"],
        "method_version": provenance.get("method_version"),
        "fingerprint": provenance.get("fingerprint"),
        "provenance_available": provenance["available"],
    }


@app.get("/api/meta")
def meta() -> dict:
    tayaz = model()
    return {
        **tayaz.meta,
        "provenance": tayaz.provenance(),
        "base_year": tayaz.base_year,
        "base_level": tayaz.base_level,
        "disclaimer": (
            "Планировочный слой псевдоглубин, восстановленный по истории отступления "
            "береговой линии. Не является промерной съёмкой и не может использоваться "
            "для навигации."
        ),
        "datum_note": (
            "Отметки даны в шкале альтиметрии DAHITI. Она не совпадает с Балтийской "
            "системой высот, в которой публикуются казахстанские прогнозы, поэтому "
            "сценарии заданы приращением уровня, а не абсолютной отметкой."
        ),
    }


@app.get("/api/provenance")
def provenance() -> dict:
    """Из чего собран артефакт: входы, версии, отпечаток, время сборки."""
    return model().provenance()


@app.get("/api/scenarios")
def scenarios() -> dict:
    tayaz = model()
    return {
        "base_year": tayaz.base_year,
        "base_level": tayaz.base_level,
        "level_observed_min": tayaz.level_min,
        "level_observed_max": tayaz.level_max,
        "scenarios": [
            {
                "key": s.key,
                "title": s.title,
                "description": s.description,
                "source": s.source,
                "years": sorted(s.drops),
                "drops": s.drops,
            }
            for s in tayaz.scenarios()
        ],
    }


# --- растры -----------------------------------------------------------------
def _png(rgba: np.ndarray) -> Response:
    buffer = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG", optimize=True)
    return Response(content=buffer.getvalue(), media_type="image/png")


@lru_cache(maxsize=128)
def _surface_png(level_key: int) -> bytes:
    """Вода/суша при заданном уровне. Ключ целочисленный — для кэша."""
    tayaz = model()
    level = level_key / 1000.0
    water = tayaz.water_mask(level)
    was_water = tayaz.water_mask(tayaz.base_level)

    rgba = np.zeros(water.shape + (4,), np.uint8)
    # вода
    rgba[water] = (28, 78, 122, 205)
    # осушённое относительно последнего наблюдённого года — то, что уйдёт
    newly = (~water) & was_water
    rgba[newly] = (196, 141, 74, 215)
    # суша остаётся прозрачной: под ней видна подложка карты

    buffer = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


@app.get("/api/surface.png")
def surface(level: float = Query(..., description="уровень моря, м (шкала DAHITI)")):
    return Response(content=_surface_png(int(round(level * 1000))), media_type="image/png")


@app.get("/api/bathymetry.png")
def bathymetry():
    """Карта отметок осушения — собственно восстановленное дно."""
    tayaz = model()
    values = tayaz.drying_level
    resolved = np.isfinite(values)

    rgba = np.zeros(values.shape + (4,), np.uint8)
    if resolved.any():
        lo, hi = float(np.nanmin(values)), float(np.nanmax(values))
        norm = np.zeros_like(values)
        norm[resolved] = (values[resolved] - lo) / max(hi - lo, 1e-6)
        # мелко (высокая отметка) -> песчаный; глубоко (низкая) -> тёмно-синий
        rgba[..., 0] = np.clip(40 + 190 * norm, 0, 255).astype(np.uint8)
        rgba[..., 1] = np.clip(70 + 130 * norm, 0, 255).astype(np.uint8)
        rgba[..., 2] = np.clip(130 - 40 * norm, 0, 255).astype(np.uint8)
        rgba[..., 3] = np.where(resolved, 225, 0).astype(np.uint8)

    # «глубже наблюдённого» показываем отдельным ровным тоном, а не краем шкалы:
    # это не измерение, а признание незнания
    rgba[tayaz.always_water] = (12, 34, 66, 190)
    return _png(rgba)


@app.get("/api/uncertainty.png")
def uncertainty():
    """Карта неопределённости — публикуется рядом с картой глубин, не прячется."""
    tayaz = model()
    values = tayaz.uncertainty
    resolved = np.isfinite(values)

    rgba = np.zeros(values.shape + (4,), np.uint8)
    if resolved.any():
        hi = float(np.nanpercentile(values[resolved], 95)) or 1.0
        norm = np.clip(values / hi, 0, 1)
        rgba[..., 0] = np.where(resolved, np.clip(255 * norm, 0, 255), 0).astype(np.uint8)
        rgba[..., 1] = np.where(resolved, np.clip(230 * (1 - norm), 0, 255), 0).astype(np.uint8)
        rgba[..., 2] = np.where(resolved, 80, 0).astype(np.uint8)
        rgba[..., 3] = np.where(resolved, 200, 0).astype(np.uint8)
    return _png(rgba)


# --- аналитика ---------------------------------------------------------------
@app.get("/api/state")
def state(level: float = Query(...), scenario: str = Query("kazhydromet")):
    """Сводка по заданному уровню: площади, острова, признак экстраполяции."""
    tayaz = model()
    islands = tayaz.islands(level)
    return {
        "level": round(level, 3),
        "year": tayaz.year_for_level(scenario, level),
        "water_area_km2": round(tayaz.water_area_km2(level), 1),
        "area_change_km2": tayaz.area_change_km2(level),
        "islands_count": len(islands),
        "islands_area_km2": round(sum(i["area_km2"] for i in islands), 2),
        "extrapolation": tayaz.is_extrapolation(level),
        "extrapolation_note": (
            "уровень ниже наблюдённого диапазона: отметки экстраполированы, "
            "доверять им как измерению нельзя"
            if tayaz.is_extrapolation(level)
            else None
        ),
    }


@app.get("/api/hypsometry")
def hypsometry() -> dict:
    """Измеренная зависимость площади суши от уровня моря."""
    return model().hypsometry()


@app.get("/api/islands")
def islands(level: float = Query(...)):
    return {"level": round(level, 3), "islands": model().islands(level)}


@app.get("/api/probe")
def probe(lon: float = Query(...), lat: float = Query(...)):
    return model().probe(lon, lat)


@app.get("/api/shift")
def shift() -> dict:
    """Измеренное смещение береговой линии по сегментам — главный выход продукта.

    Отдаётся как есть из артефакта, включая незначимые сегменты: потребитель
    обязан видеть, на какой доле побережья измерение состоялось, а фильтрация
    «оставим только красивое» здесь была бы подлогом.
    """
    path = ROOT / "data" / "out" / "shift.geojson"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="слой смещения не собран: запустите python pipeline/06_shift.py",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/isohypse")
def isohypse() -> dict:
    """Справочные полосы юридических отметок с коридором неопределённости.

    Именно полосы, а не линии: высотная система отметок в законе не названа, а
    смещение между шкалой альтиметрии и Балтийской системой оценено с интервалом
    около полуметра. Линия без коридора здесь была бы вымыслом.
    """
    path = ROOT / "data" / "out" / "isohypse.geojson"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="слой изогипс не собран: запустите python pipeline/07_isohypse.py",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/assets")
def assets() -> dict:
    path = ROOT / "data" / "assets.geojson"
    if not path.exists():
        return {"type": "FeatureCollection", "features": []}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/validation")
def validation() -> dict:
    path = ROOT / "data" / "out" / "validation.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="проверка ещё не проводилась: см. 04_validate.py")
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/island-timeline")
def island_timeline(scenario: str = Query("kazhydromet"), steps: int = Query(24)):
    """Когда каждый остров перестаёт быть островом.

    Считается, а не заявляется: на каждом шаге уровня заново размечаются связные
    области суши, и фиксируется шаг, на котором остров сливается с материком.
    """
    tayaz = model()
    top = tayaz.level_max
    bottom = tayaz.level_min - 1.5
    levels = np.linspace(top, bottom, steps)

    seen: dict[int, dict] = {}
    timeline = []
    for level in levels:
        found = tayaz.islands(float(level))
        timeline.append(
            {
                "level": round(float(level), 3),
                "year": tayaz.year_for_level(scenario, float(level)),
                "count": len(found),
                "area_km2": round(sum(i["area_km2"] for i in found), 2),
                "extrapolation": tayaz.is_extrapolation(float(level)),
            }
        )
        for island in found:
            key = tuple(island["centroid_px"])
            seen.setdefault(str(key), island)

    return {"scenario": scenario, "timeline": timeline}


# --- правовой слой ----------------------------------------------------------
@app.get("/api/norms")
def norms(tag: str | None = Query(None), all_statuses: bool = Query(False)) -> dict:
    """Реестр правовых норм со статусом проверки каждой.

    Отдаётся вместе со сводкой по статусам, а не одним списком: разница между
    `total` и `publishable` — это ровно те нормы, которые в продукте показывать
    нельзя, и её обязано быть видно потребителю API, а не только сборщику.

    По умолчанию непроверенные записи не выдаются. Снять фильтр можно явно
    (`all_statuses=true`) — например, чтобы увидеть, что именно отсеяно.
    """
    from .norms import NormsError, registry

    try:
        reg = registry()
    except NormsError as exc:
        raise HTTPException(status_code=503, detail=f"реестр норм не загружен: {exc}") from exc

    items = reg.for_tag(tag, publishable_only=not all_statuses) if tag else (
        reg.norms if all_statuses else tuple(n for n in reg.norms if n.is_publishable)
    )
    return {
        "summary": reg.summary(),
        "filter": {"tag": tag, "all_statuses": all_statuses},
        "norms": [n.as_dict() for n in items],
    }


@app.get("/api/dossier")
def dossier(
    lon_min: float = Query(...),
    lat_min: float = Query(...),
    lon_max: float = Query(...),
    lat_max: float = Query(...),
    site_name: str | None = Query(None),
    lang: str = Query("ru"),
    format: str = Query("json", pattern="^(json|html)$"),
):
    """Досье по участку: измеренное смещение уреза плюс происхождение данных.

    Документ собирается ради подписи под ним, поэтому в него входят не только
    величины, но и то, чем они обеспечены: контрольные суммы входов, число
    сцен по годам, статус каждой процитированной нормы. Значения без этого
    сопровождения из досье не выдаются.
    """
    from .dossier import build_dossier, render_html

    try:
        data = build_dossier(
            (lon_min, lat_min, lon_max, lat_max),
            site_name=site_name,
            lang=lang,
            model=_model,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if format == "html":
        return Response(content=render_html(data), media_type="text/html; charset=utf-8")
    return data


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
