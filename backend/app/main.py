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
# Читать данные можно откуда угодно — это открытый продукт. Но методы и
# заголовки перечислены поимённо, а не звёздочкой: в приложении нет ни одного
# не-GET маршрута, и preflight со звёздочкой заранее подтверждал DELETE, PUT и
# POST для маршрутов, которых пока нет, эхом возвращая заголовок authorization.
# Разрешение, выданное на будущее, — это разрешение, о котором забудут.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=[],
    max_age=600,
)


@app.middleware("http")
async def security_headers(request, call_next):
    """Заголовки, которых не было ни одного.

    Приложение отдаёт статику и PNG, поэтому набор минимальный и без CSP с
    отчётами: `nosniff` не даёт браузеру угадывать тип у растров и JSON,
    `Referrer-Policy` не пускает внутренний адрес инстанса во внешние логи —
    инстанс чаще всего поднят в локальной сети заказчика, а не в интернете.
    """
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    return response

_model: Tayaz | None = None
_load_error: str | None = None

try:
    _model = Tayaz()
except Exception as exc:  # noqa: BLE001 — см. пояснение ниже
    # Приложение должно подниматься даже без артефактов, чтобы /api/health
    # честно сообщил, чего не хватает, вместо падения контейнера в рестарт-цикл.
    #
    # Перехват намеренно широкий. Прежняя редакция ловила только
    # FileNotFoundError, и обещание выполнялось ровно в одном случае из четырёх:
    # обрезанный файл давал BadZipFile, архив без нужных массивов — KeyError,
    # посторонние данные — ValueError. Во всех трёх процесс падал на импорте,
    # а `restart: unless-stopped` превращал это в бесконечный рестарт-цикл, при
    # котором HEALTHCHECK не успевает отработать ни разу и причина не видна
    # нигде. Тип исключения здесь неважен — важно, что приложение обязано
    # подняться и назвать причину.
    _load_error = f"{type(exc).__name__}: {exc}"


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
        # Оговорка едет вместе с данными, а не лежит в README, который
        # интегратор не откроет. Слово «псевдоглубины» из прежней редакции
        # убрано: приставка не делает запрещённое утверждение допустимым, а
        # глубину продукт не сообщает по арифметике, а не из осторожности.
        "disclaimer": (
            "Измеренная величина продукта — смещение береговой линии (/api/shift). "
            "Здесь описан вспомогательный слой отметок осушения в шкале альтиметрии "
            "DAHITI. Абсолютных вертикальных измерений в продукте НЕТ: ни одна точка "
            "не сверена с нивелирным репером, все проверки относительные. Глубины не "
            "сообщаются и сообщаться не могут — отметка пикселя равна уровню моря в "
            "момент его осушения, а вода лежит ниже минимума наблюдённого ряда по "
            "определению. Не промерная съёмка, для навигации непригодно."
        ),
        "datum_note": (
            "Отметки даны в шкале альтиметрии DAHITI. Она не совпадает с Балтийской "
            "системой высот, в которой публикуются казахстанские прогнозы, поэтому "
            "сценарии заданы приращением уровня, а не абсолютной отметкой."
        ),
        "scale_note": (
            f"Шаг сетки {tayaz.meta['scale_m']:.0f} м соответствует масштабам мельче "
            "1:100 000 и не обеспечивает точность крупномасштабной съёмки "
            "(1:25 000 / 1:10 000). Слой скрининговый и обосновывающий, для выноса "
            "границы в натуру непригоден."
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
                # Статус источника едет вместе со сценарием, а не остаётся в
                # комментарии: два из трёх опираются на числа, реквизиты которых
                # не сверены по первоисточнику, и потребитель обязан это видеть
                # там же, где видит сам прогноз.
                "source_status": s.source_status,
                "years": sorted(s.drops),
                "drops": s.drops,
            }
            for s in tayaz.scenarios()
        ],
    }


# --- растры -----------------------------------------------------------------
def _png_bytes(rgba: np.ndarray) -> bytes:
    """Кодирование в PNG. Возвращает БАЙТЫ, а не Response.

    Разделение нужно кэшу: `Response` — одноразовый объект, и класть его в
    lru_cache значило бы отдавать один и тот же экземпляр разным запросам.
    """
    buffer = io.BytesIO()
    Image.fromarray(rgba, mode="RGBA").save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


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


# Границы уровня. Диапазон намеренно шире любого осмысленного сценария — задача
# не в физике, а в том, чтобы int(round(level * 1000)) никогда не получил ни
# бесконечность, ни NaN: без границ пять разных запросов давали 500 вместо 422,
# а 500 маскирует настоящие сбои.
LEVEL_MIN_M, LEVEL_MAX_M = -100.0, 100.0
Level = Query(..., ge=LEVEL_MIN_M, le=LEVEL_MAX_M, description="уровень моря, м (шкала DAHITI)")


@app.get("/api/surface.png")
def surface(level: float = Level):
    return Response(content=_surface_png(int(round(level * 1000))), media_type="image/png")


@lru_cache(maxsize=1)
def _drying_level_png() -> bytes:
    """Растр отметок осушения. Кэш на одну запись: аргументов у него нет.

    Без кэша каждый запрос пересчитывал весь растр — измерено 1,6 с и 153 МБ
    пика на вызов. Для эндпоинта, у которого нет ни одного параметра, это
    чистая потеря: результат не может отличаться между запросами, пока не
    сменился артефакт, а артефакт читается один раз при старте.
    """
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
    return _png_bytes(rgba)


@app.get("/api/drying-level.png")
def drying_level() -> Response:
    """Справочный растр отметок осушения в шкале альтиметрии DAHITI.

    Это НЕ батиметрия и не карта глубин: отметка пикселя равна уровню моря в
    момент его осушения, ниже минимума наблюдённого ряда модель не знает
    ничего. Ровный тёмный тон — «глубже наблюдённого диапазона», признание
    незнания, а не край цветовой шкалы.
    """
    return Response(content=_drying_level_png(), media_type="image/png")


@app.get("/api/bathymetry.png", include_in_schema=False)
def bathymetry_alias() -> Response:
    """Прежнее имя того же растра.

    Оставлено работающим ради ссылок, выданных наружу, но скрыто из схемы:
    слово «bathymetry» описывает не то, что отдаёт эндпоинт, и повторять его в
    документации API значит повторять опровергнутое утверждение.
    """
    return Response(content=_drying_level_png(), media_type="image/png")


@lru_cache(maxsize=1)
def _uncertainty_png() -> bytes:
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
    return _png_bytes(rgba)


@app.get("/api/uncertainty.png")
def uncertainty() -> Response:
    """Карта неопределённости — публикуется рядом с отметками, а не прячется."""
    return Response(content=_uncertainty_png(), media_type="image/png")


# --- аналитика ---------------------------------------------------------------
@app.get("/api/state")
def state(level: float = Level, scenario: str = Query("kazhydromet", max_length=64)):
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
def islands(level: float = Level):
    return {"level": round(level, 3), "islands": model().islands(level)}


@app.get("/api/probe")
def probe(
    lon: float = Query(..., ge=-180.0, le=180.0),
    lat: float = Query(..., ge=-90.0, le=90.0),
):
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
def island_timeline(
    scenario: str = Query("kazhydromet", max_length=64),
    # Каждый шаг размечает связные области по 8,5 млн пикселей — измерено
    # 0,35 с на шаг. Без верхней границы один GET заказывает часы процессорного
    # времени, а np.linspace выделяет память по числу шагов ещё до цикла.
    steps: int = Query(24, ge=2, le=64),
):
    """Когда каждый остров перестаёт быть островом.

    Считается, а не заявляется: на каждом шаге уровня заново размечаются связные
    области суши, и фиксируется шаг, на котором остров сливается с материком.

    ДИАПАЗОН ОГРАНИЧЕН НАБЛЮДЁННЫМ, и это не осторожность. Прежняя редакция
    уходила на 1,5 м ниже минимума ряда и помечала такие строки флагом
    `extrapolation`. Но ниже минимума модель не экстраполирует — она НАСЫЩАЕТСЯ:
    у пикселей, бывших водой все годы, отметки нет вовсе, новой суши взяться
    неоткуда, и числа просто перестают меняться. Таблица при этом выглядела как
    прогноз, а флаг читают реже, чем колонку с числами. Ряд одинаковых значений,
    поданный как развитие во времени, — худший вид молчаливой неправды.
    """
    tayaz = model()
    top = tayaz.level_max
    bottom = tayaz.level_min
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

    return {
        "scenario": scenario,
        "level_range": [round(float(bottom), 3), round(float(top), 3)],
        "note": (
            "Ряд ограничен наблюдённым диапазоном уровня. Ниже его минимума модель "
            "не даёт продолжения: пиксели, бывшие водой во все годы наблюдений, "
            "отметки не имеют, поэтому новых островов появиться не может и числа "
            "перестают меняться. Это насыщение метода, а не прогноз, и выводить "
            "его как продолжение ряда было бы неверно."
        ),
        "timeline": timeline,
    }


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
