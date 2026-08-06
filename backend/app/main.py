"""
TAYAZ — HTTP-интерфейс.

Главное, что отдаёт этот слой, — измеренное смещение береговой линии по
участкам (`/api/v1/shift`). Остальное справочное: поверхность отметок осушения,
карта неопределённости, граница воды при заданном уровне, острова, изогипсы
закона с коридором, реестр норм и подписываемое досье по участку.

Контракт версионирован: опираться следует на `/api/v1/...`, прежние пути без
версии продолжают работать и ведут туда же.

Все растры рендерятся из numpy в PNG на лету — это дешевле, чем держать тайловый
сервер, и позволяет приложению запускаться одной командой без внешних сервисов.
"""

from __future__ import annotations

import io
import json
import os
import time
import uuid
from collections import deque
from functools import lru_cache
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .model import OUT_DIR, Tayaz

ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = ROOT / "frontend" / "static"

# --- настройка эксплуатации -------------------------------------------------
# Всё, что зависит от площадки развёртывания, читается из окружения, а не зашито.
# Умолчания выбраны так, чтобы запуск «из коробки» оставался безопасным: сеть
# открыта на чтение, но частота ограничена, а служебные сведения не раскрываются.

def _env_list(name: str, default: str) -> list[str]:
    raw = os.getenv(name, default).strip()
    return [item.strip() for item in raw.split(",") if item.strip()]


ALLOWED_ORIGINS = _env_list("TAYAZ_ALLOWED_ORIGINS", "*")
# Ограничение частоты на адрес. Дешёвое, в памяти процесса: у продукта один
# экземпляр и нет общего хранилища, а ставить Redis ради счётчика — сложность,
# которой здесь нечего защищать. Оно не отражает распределённую атаку и не
# претендует на это; его задача — не дать одному клиенту занять все воркеры
# тяжёлыми растрами.
RATE_LIMIT_REQUESTS = int(os.getenv("TAYAZ_RATE_LIMIT", "300"))
RATE_LIMIT_WINDOW_S = int(os.getenv("TAYAZ_RATE_WINDOW_S", "60"))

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
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "HEAD", "OPTIONS"],
    allow_headers=[],
    max_age=600,
)


_requests_by_client: dict[str, deque] = {}


def _rate_limited(client: str) -> bool:
    """Скользящее окно по адресу. Возвращает True, если лимит исчерпан.

    Нулевой или отрицательный лимит выключает ограничение: это нужно для
    прогонов, где обращения идут пачкой от одного адреса.
    """
    if RATE_LIMIT_REQUESTS <= 0:
        return False
    now = time.monotonic()
    window = _requests_by_client.setdefault(client, deque())
    while window and now - window[0] > RATE_LIMIT_WINDOW_S:
        window.popleft()
    if len(window) >= RATE_LIMIT_REQUESTS:
        return True
    window.append(now)
    # Словарь чистится от опустевших очередей, иначе он растёт на каждый новый
    # адрес и превращается в утечку, заметную только через сутки работы.
    if len(_requests_by_client) > 4096:
        for key in [k for k, v in _requests_by_client.items() if not v]:
            del _requests_by_client[key]
    return False


@app.middleware("http")
async def operations(request, call_next):
    """Идентификатор запроса, ограничение частоты и заголовки безопасности.

    Идентификатор нужен для разбора обращений: без него жалоба «у меня отдалась
    ерунда» неразрешима, потому что в журнале нечего искать. Он возвращается
    клиенту и печатается в строке журнала.

    Ограничение частоты и заголовки — см. пояснения у соответствующих констант.
    """
    request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    client = request.client.host if request.client else "unknown"
    started = time.monotonic()

    if request.url.path.startswith("/api/") and _rate_limited(client):
        response = Response(
            content=json.dumps(
                {
                    "detail": "превышена частота запросов",
                    "limit_per_window": RATE_LIMIT_REQUESTS,
                    "window_seconds": RATE_LIMIT_WINDOW_S,
                },
                ensure_ascii=False,
            ),
            status_code=429,
            media_type="application/json",
        )
    else:
        response = await call_next(request)

    elapsed_ms = (time.monotonic() - started) * 1000
    response.headers["X-Request-Id"] = request_id
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")

    if request.url.path.startswith("/api/"):
        # Журнал строкой JSON: его читают машиной чаще, чем глазами.
        print(
            json.dumps(
                {
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                    "status": response.status_code,
                    "ms": round(elapsed_ms, 1),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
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


@app.get("/api/live")
def live() -> dict:
    """Жив ли процесс. Ничего не проверяет и не должен.

    Разделение с готовностью не формальность: перезапускать контейнер, у
    которого не доехали артефакты, бессмысленно — после перезапуска они не
    появятся, а оркестратор будет крутить его вечно. Живость отвечает на вопрос
    «нужен ли перезапуск», готовность — «можно ли слать трафик».
    """
    return {"status": "alive"}


@app.get("/api/ready")
def ready() -> Response:
    """Готово ли приложение отдавать данные."""
    payload = {"status": "ready" if _model is not None else "not_ready"}
    if _model is None:
        payload["reason"] = _load_error
        return Response(
            content=json.dumps(payload, ensure_ascii=False),
            status_code=503,
            media_type="application/json",
        )
    payload["fingerprint"] = _model.provenance().get("fingerprint")
    return Response(content=json.dumps(payload, ensure_ascii=False), media_type="application/json")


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
    path = OUT_DIR / "shift.geojson"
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
    path = OUT_DIR / "isohypse.geojson"
    if not path.exists():
        raise HTTPException(
            status_code=404,
            detail="слой изогипс не собран: запустите python pipeline/07_isohypse.py",
        )
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/assets")
def assets() -> dict:
    # Слой лежит в каталоге артефактов вместе с моделью: он привязан к области
    # интереса, и раздельное хранение уже привело к тому, что после расширения
    # области приложение отдавало объекты прежнего прямоугольника.
    path = OUT_DIR / "assets.geojson"
    if not path.exists():
        return {"type": "FeatureCollection", "features": []}
    return json.loads(path.read_text(encoding="utf-8"))


@app.get("/api/validation")
def validation() -> dict:
    path = OUT_DIR / "validation.json"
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


def _publish_versioned_contract() -> int:
    """Дублирует все маршруты под /api/v1.

    ЗАЧЕМ. Продукт отдаёт данные в чужие системы, и путь без версии — обещание,
    которого нельзя сдержать: любое изменение схемы ломает потребителя молча.
    Версионированный путь объявляет контракт, а прежний остаётся работать, чтобы
    уже выданные ссылки не превратились в 404.

    Дублирование программное, а не копированием обработчиков: две руками
    написанные копии разъедутся при первой же правке, и разъедутся тихо.
    """
    from fastapi.routing import APIRoute

    added = 0
    for route in list(app.routes):
        if not isinstance(route, APIRoute) or not route.path.startswith("/api/"):
            continue
        app.add_api_route(
            "/api/v1" + route.path[len("/api") :],
            route.endpoint,
            methods=list(route.methods or ["GET"]),
            response_model=route.response_model,
            name=f"v1_{route.name}",
            # Из схемы скрыт ПРЕЖНИЙ путь, а не версионированный: в документации
            # должен быть виден тот контракт, на который следует опираться.
            include_in_schema=True,
        )
        route.include_in_schema = False
        added += 1
    return added


_VERSIONED_ROUTES = _publish_versioned_contract()


if STATIC_DIR.exists():
    app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
