"""
Общий слой для работы с Google Earth Engine.

TAYAZ использует GEE только на этапе ПРЕДВЫЧИСЛЕНИЯ (build-time). Готовое
приложение работает офлайн на артефактах из data/out и не требует ни аккаунта
GEE, ни сети. Это осознанное решение: по Положению хакатона комиссия должна
развернуть проект самостоятельно, без участия команды.

Годовые водные маски считаются по Landsat Collection 2 Level-2 (поверхностное
отражение) индексом MNDWI = (Green - SWIR1) / (Green + SWIR1). Порог MNDWI > 0
— общепринятая граница вода/суша для открытой воды (Xu, 2006).

Почему не JRC Global Surface Water как основной источник масок: над пустыней
Мангистау JRC помечает значительную часть СУШИ как "no data" (waterClass = 0),
поэтому осушённый пиксель уходит не в класс "не вода", а в пропуск — то есть
теряется именно тот сигнал, который мы измеряем. JRC используется как
НЕЗАВИСИМАЯ проверка наших масок на годах перекрытия (см. 04_validate.py).
"""

from __future__ import annotations

import io
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np

# --- Область интереса -------------------------------------------------------
# Северо-восточное мелководье казахстанского сектора: залив Северный Култук,
# полуостров Тюб-Караган, острова Тюленьего архипелага. Именно здесь отступление
# берега максимально (30-40 км по данным КазНИИ Каспийского моря) и именно здесь
# расположен государственный природный резерват «Каспий итбалығы».
# v1 (50.4, 44.2, 53.2, 46.3) обрезала явление: 23% обнажившейся полосы упиралось
# в восточный край кадра, а Актау, водозаборы МАЭК, Баутино и Форт-Шевченко лежали
# за его пределами. v2 расширена на восток (Северный Култук целиком), на юг (Актау
# и МАЭК) и на запад (Тюб-Караган, Баутино).
AOI_BOUNDS = tuple(
    float(x) for x in os.getenv("TAYAZ_AOI", "49.8,43.4,54.0,46.6").split(",")
)  # lon_min, lat_min, lon_max, lat_max

# UTM zone 39N — метрическая проекция, квадратные пиксели.
CRS = "EPSG:32639"

# Разрешение сетки. Landsat native = 30 м; 120 м выбрано для MVP, чтобы весь
# 35-летний стек влезал в память и артефакты помещались в репозиторий.
# Меняется одной строкой — см. docs/DECISIONS.md, решение D-04.
SCALE_M = 120

# Летнее окно: безлёдный период, минимум сгонно-нагонных штормов.
SUMMER_START_DOY = 152  # 1 июня
SUMMER_END_DOY = 258  # 15 сентября

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
OUT_DIR = ROOT / "data" / "out"

_INITIALISED = False


def init_ee() -> None:
    """Инициализирует Earth Engine.

    Порядок: service account из GEE_KEY_JSON -> личные учётные данные
    (`earthengine authenticate`) -> учётные данные по умолчанию.
    """
    global _INITIALISED
    if _INITIALISED:
        return

    import ee

    project = os.getenv("GEE_PROJECT", "").strip()
    key_path = os.getenv("GEE_KEY_JSON", "").strip()
    email = os.getenv("GEE_SERVICE_ACCOUNT_EMAIL", "").strip()

    if key_path and email and os.path.exists(key_path):
        creds = ee.ServiceAccountCredentials(email, key_path)
        ee.Initialize(credentials=creds, project=project or None)
    elif project:
        ee.Initialize(project=project)
    else:
        ee.Initialize()

    _INITIALISED = True


def aoi():
    import ee

    # geodesic=False — прямоугольник в плоских координатах, а не по дуге.
    return ee.Geometry.Rectangle(list(AOI_BOUNDS), "EPSG:4326", False)


# --- Landsat: гармонизация коллекций ---------------------------------------
# Collection 2 Level-2 хранит поверхностное отражение целыми числами.
# Физическое значение = DN * 2.75e-5 - 0.2.
_SENSORS = {
    "LANDSAT/LT05/C02/T1_L2": {"green": "SR_B2", "swir1": "SR_B5"},
    "LANDSAT/LE07/C02/T1_L2": {"green": "SR_B2", "swir1": "SR_B5"},
    "LANDSAT/LC08/C02/T1_L2": {"green": "SR_B3", "swir1": "SR_B6"},
    "LANDSAT/LC09/C02/T1_L2": {"green": "SR_B3", "swir1": "SR_B6"},
}


def _mask_and_index(image, green_band: str, swir_band: str):
    """Убирает облака/тени/снег по QA_PIXEL и возвращает MNDWI."""
    import ee

    qa = image.select("QA_PIXEL")
    # Биты QA_PIXEL (Landsat C2): 1 — dilated cloud, 3 — cloud, 4 — cloud shadow,
    # 5 — snow. Годным считаем пиксель, у которого все четыре бита нулевые.
    bad = (
        qa.bitwiseAnd(1 << 1)
        .Or(qa.bitwiseAnd(1 << 3))
        .Or(qa.bitwiseAnd(1 << 4))
        .Or(qa.bitwiseAnd(1 << 5))
    )
    scaled = image.select([green_band, swir_band]).multiply(2.75e-5).add(-0.2)
    green = scaled.select(green_band)
    swir = scaled.select(swir_band)
    mndwi = green.subtract(swir).divide(green.add(swir)).rename("mndwi")
    # Арифметические операции в Earth Engine ТЕРЯЮТ свойства изображения, в том
    # числе system:time_start. Без явного переноса любая последующая фильтрация
    # по датам возвращает пустую коллекцию — молча, без ошибки.
    return mndwi.updateMask(bad.Not()).copyProperties(image, ["system:time_start"])


def landsat_summer_collection(year: int, start_doy: int | None = None, end_doy: int | None = None):
    """Коллекция сцен года с посчитанным MNDWI и убранными облаками.

    Границы окна параметризованы, чтобы подпериод отбирался ДО преобразования:
    фильтровать по датам после map нельзя (см. _mask_and_index).
    """
    import ee

    region = aoi()
    start = ee.Date.fromYMD(year, 1, 1).advance((start_doy or SUMMER_START_DOY) - 1, "day")
    end = ee.Date.fromYMD(year, 1, 1).advance((end_doy or SUMMER_END_DOY) - 1, "day")

    parts = []
    for coll_id, bands in _SENSORS.items():
        coll = (
            ee.ImageCollection(coll_id)
            .filterBounds(region)
            .filterDate(start, end)
            .map(lambda im, b=bands: _mask_and_index(im, b["green"], b["swir1"]))
        )
        parts.append(coll)

    merged = ee.ImageCollection(parts[0])
    for extra in parts[1:]:
        merged = merged.merge(extra)
    return merged


def landsat_water_sum_count(year: int, chunk: int, chunks: int):
    """Сумма «водных» наблюдений и их число за часть летнего окна.

    ЗАЧЕМ ДЕЛЕНИЕ. Даже потоковое среднее по всей коллекции упирается в
    «User memory limit exceeded», когда над расширенной областью за лето
    накапливается 150-200 сцен: Earth Engine открывает их параллельно.

    Деление по ВРЕМЕНИ точное, в отличие от любых приближений: доля воды за всё
    окно восстанавливается из частей тождественно,
        frac = (sum_1 + ... + sum_K) / (n_1 + ... + n_K),
    поэтому результат не зависит от числа частей. Деление по пространству
    потребовало бы согласования сеток между запросами и давало бы швы.
    """
    import ee

    span = SUMMER_END_DOY - SUMMER_START_DOY
    start_doy = SUMMER_START_DOY + span * chunk // chunks
    end_doy = SUMMER_START_DOY + span * (chunk + 1) // chunks

    part = landsat_summer_collection(year, start_doy, end_doy).map(
        lambda image: ee.Image(image).select("mndwi").gt(0).rename("water")
    )

    if part.size().getInfo() == 0:
        return None

    water_sum = part.sum().unmask(0).rename("water_sum").toUint8()
    # uint8, а не uint16: в подпериоде летнего окна сцен десятки, а ответ
    # getDownloadURL ограничен 48 МБ, и на расширенной области два бэнда по два
    # байта в лимит уже не влезают. Насыщение проверяется в 02_masks.py.
    count = part.count().unmask(0).rename("count").toUint8()
    return water_sum.addBands(count)


def landsat_water_fraction(year: int):
    """Доля летних сцен, в которых пиксель классифицирован как вода, и их число.

    ПОЧЕМУ НЕ МЕДИАНА КОМПОЗИТА. Изначально маска считалась как median(MNDWI) > 0.
    На расширенной области интереса при сотне с лишним сцен это упирается в
    ответ Earth Engine «User memory limit exceeded»: медиана обязана держать все
    значения пикселя одновременно.

    Замена точная, а не приблизительная. Для непрерывной величины
        median(x) > 0  <=>  более половины наблюдений больше нуля
                       <=>  mean( 1[x > 0] ) > 0.5
    то есть порог по медиане тождественно равен порогу 0,5 по доле «водных»
    наблюдений. Среднее считается потоково и памяти почти не требует.

    Возвращает (доля воды, число валидных наблюдений) — второе нужно, чтобы
    отличить «сухо» от «нет данных».
    """
    binary = landsat_summer_collection(year).map(
        lambda image: image.select("mndwi").gt(0).rename("water")
    )
    return binary.mean().rename("fraction"), binary.count().rename("observations")


def landsat_scene_count(year: int) -> int:
    """Сколько летних сцен Landsat доступно над AOI в этом году."""
    return int(landsat_summer_collection(year).size().getInfo())


def fetch_array(image, scale: int = SCALE_M, retries: int = 4) -> np.ndarray:
    """Скачивает изображение как numpy-массив через getDownloadURL(format=NPY).

    Возвращает structured array; вызывающий выбирает нужное поле по имени банда.
    Формат NPY выбран вместо GeoTIFF, чтобы не тащить в зависимости rasterio/GDAL:
    для предвычисления достаточно чистого numpy.
    """
    last_error: Optional[Exception] = None
    detail = ""
    for attempt in range(retries):
        try:
            url = image.getDownloadURL(
                {"region": aoi(), "scale": scale, "crs": CRS, "format": "NPY"}
            )
            raw = urllib.request.urlopen(url, timeout=600).read()
            return np.load(io.BytesIO(raw))
        except urllib.error.HTTPError as exc:
            # Тело ответа Earth Engine содержит настоящую причину ("User memory
            # limit exceeded", "Image.reduce: too many pixels" и т.п.). Без него
            # в логе остаётся бесполезное "HTTP Error 400: Bad Request", и на
            # диагностику уходит час.
            try:
                detail = exc.read().decode("utf-8", "replace")[:400]
            except Exception:  # noqa: BLE001 — тело может быть уже прочитано
                detail = ""
            last_error = exc
            if exc.code == 400:
                # 400 — это отказ по существу запроса, повторять бессмысленно.
                break
            time.sleep(4 * (attempt + 1))
        except (urllib.error.URLError, OSError) as exc:
            last_error = exc
            # GEE отдаёт 429/500 при перегрузке — экспоненциальная пауза.
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(
        f"не удалось скачать растр: {last_error}"
        + (f" | ответ Earth Engine: {detail}" if detail else "")
    ) from last_error


def grid_meta(shape: tuple[int, int]) -> dict:
    """Метаданные сетки для привязки массива к карте.

    GEE возвращает массив, покрывающий AOI в проекции CRS. Для веб-карты
    достаточно углов AOI в WGS-84 — MapLibre накладывает картинку по четырём
    углам, а лёгкое различие проекций на таком масштабе визуально незаметно.
    Точная привязка (affine в UTM) кладётся рядом для воспроизводимости.
    """
    lon_min, lat_min, lon_max, lat_max = AOI_BOUNDS
    height, width = shape
    return {
        "aoi_wgs84": {
            "lon_min": lon_min,
            "lat_min": lat_min,
            "lon_max": lon_max,
            "lat_max": lat_max,
        },
        "crs": CRS,
        "scale_m": SCALE_M,
        "width": width,
        "height": height,
    }
