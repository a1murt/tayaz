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
# v3 покрывает ВСЁ казахстанское побережье Каспия.
#
# Границы получены не на глаз, а из данных: граница Казахстана (USDOS/LSIB_SIMPLE)
# в западном секторе идёт по берегу, поэтому её охват и есть побережье. Замер по
# широтам дал западную кромку суши от 48,54 в.д. на севере (устье Урала, стык с
# Россией) до 52,67 в.д. на юге (стык с Туркменистаном), а южная оконечность
# территории — 41,25 с.ш. Границы ниже взяты с запасом от этих значений.
#
# v1 (50.4, 44.2, 53.2, 46.3) обрезала явление: 23% обнажившейся полосы упиралось
# в восточный край кадра. v2 (49.8, 43.4, 54.0, 46.6) добавила Северный Култук,
# Актау и Тюб-Караган, но всё ещё резала берег: 29 сегментов из 606 упирались в
# край сетки, а южнее области оставалось около 89 км побережья.
AOI_BOUNDS = tuple(
    float(x) for x in os.getenv("TAYAZ_AOI", "48.6,41.2,54.2,47.2").split(",")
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
# Каталог артефактов переключается переменной окружения. Это не удобство, а
# требование порядка выпуска: пересчёт обязан идти в ОТДЕЛЬНЫЙ каталог, иначе
# он затрёт работающие артефакты до того, как затвор проверит новый набор
# (docs/OPERATIONS.md, раздел 4). Прежде переменная была описана в руководстве,
# но не читалась ни одним модулем — то есть документированный порядок выпуска
# фактически писал поверх рабочих данных.
OUT_DIR = Path(os.getenv("TAYAZ_OUT_DIR") or (ROOT / "data" / "out"))

# Каталог масок именуется по области интереса, чтобы растры разной геометрии не
# смешивались в одной папке. Умолчание живёт ЗДЕСЬ, рядом с самой областью, а не
# в каждом читающем маски скрипте: раньше оно было выписано в четырёх местах
# (02_masks, 03_fit, 06_shift, run_all.sh) и при переходе на v3 осталось равным
# v2 во всех четырёх. Прогон с умолчаниями взял бы маски прежней области, но
# записал бы в паспорт углы нынешней — то есть выдал бы модель, у которой каждый
# пиксель стоит не на своём месте, и по карте это выглядело бы правдоподобно.
AOI_NAME = os.getenv("TAYAZ_AOI_NAME", "v3")
MASK_DIR = (
    Path(os.environ["TAYAZ_MASK_DIR"])
    if os.getenv("TAYAZ_MASK_DIR")
    else RAW_DIR / f"masks_{AOI_NAME}"
)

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


# Порог, за которым скачивание автоматически режется на полосы. Ответ
# getDownloadURL ограничен 48 МБ, а вызывающий заранее не знает ни числа бандов,
# ни их типа: `check_against_etopo` тянет четырёхбайтовый рельеф, маски — два
# однобайтовых банда. Поэтому порог задан в ПИКСЕЛЯХ из расчёта восьми байт на
# пиксель — худший реалистичный случай, — и полосы подбираются под 32 МБ.
_TILE_ABOVE_PIXELS = 12_000_000
_TILE_TARGET_BYTES = 32_000_000
_ASSUMED_BYTES_PER_PIXEL = 8


def fetch_array(image, scale: int = SCALE_M, retries: int = 4) -> np.ndarray:
    """Скачивает изображение как numpy-массив через getDownloadURL(format=NPY).

    Возвращает structured array; вызывающий выбирает нужное поле по имени банда.
    Формат NPY выбран вместо GeoTIFF, чтобы не тащить в зависимости rasterio/GDAL:
    для предвычисления достаточно чистого numpy.

    На больших областях скачивание режется на полосы АВТОМАТИЧЕСКИ. Полагаться на
    то, что каждый вызывающий вспомнит про лимит, нельзя: отказ приходит на
    середине многочасового прогона и выглядит как «HTTP Error 400».
    """
    grid = target_grid()
    if grid.height * grid.width > _TILE_ABOVE_PIXELS:
        rows = max(
            1, _TILE_TARGET_BYTES // (grid.width * _ASSUMED_BYTES_PER_PIXEL)
        )
        return fetch_array_tiled(image, rows_per_tile=rows, scale=scale)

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


def target_grid():
    """Сетка целевого растра — та же, что у `pipeline/geo.Grid`.

    Нужна, чтобы нарезка на полосы шла ПО СЕТКЕ, а не по градусам: только так
    полосы стыкуются без шва.
    """
    import sys
    from pathlib import Path as _Path

    sys.path.insert(0, str(_Path(__file__).resolve().parent))
    from geo import Grid  # noqa: E402

    lon_min, lat_min, lon_max, lat_max = AOI_BOUNDS
    return Grid(
        {"lon_min": lon_min, "lat_min": lat_min, "lon_max": lon_max, "lat_max": lat_max},
        CRS,
        SCALE_M,
    )


def fetch_array_tiled(image, rows_per_tile: int = 1200, scale: int = SCALE_M) -> np.ndarray:
    """Скачивание растра горизонтальными полосами со сшивкой.

    ЗАЧЕМ. Ответ `getDownloadURL` ограничен 48 МБ. На расширенной области два
    однобайтовых банда по 21,9 млн пикселей дают 43,8 МБ — формально проходит,
    но запас в четыре мегабайта означает, что первый же лишний банд или чуть
    большая область упрутся в отказ, причём на середине многочасового прогона.

    ПОЧЕМУ ПОЛОСЫ ЗАДАЮТСЯ В МЕТРАХ, А НЕ В ГРАДУСАХ. Earth Engine привязывает
    начало отсчёта к кратному шагу сетки в СВОЕЙ проекции. Прямоугольник в
    градусах у каждой полосы получил бы собственный габарит в UTM и собственное
    округление — полосы разъехались бы на пиксель, и шов был бы виден только на
    готовой карте. Границы полос берутся кратными шагу от начала общей сетки,
    поэтому стыковка точная по построению, и это проверяется формой результата.
    """
    import ee

    grid = target_grid()
    result = None

    for row0 in range(0, grid.height, rows_per_tile):
        rows = min(rows_per_tile, grid.height - row0)
        north = grid.origin_north - row0 * scale
        south = north - rows * scale
        east = grid.origin_east + grid.width * scale

        # geodesic=False — прямоугольник в плоских координатах проекции.
        strip = ee.Geometry.Rectangle(
            [grid.origin_east, south, east, north], CRS, False
        )
        url_image = image.clip(strip)
        raw = _download(url_image, strip, scale)

        if result is None:
            result = np.empty((grid.height, grid.width), dtype=raw.dtype)
        if raw.shape != (rows, grid.width):
            raise RuntimeError(
                f"полоса {row0}:{row0 + rows} пришла в форме {raw.shape}, "
                f"ожидалось {(rows, grid.width)} — нарезка разъехалась с сеткой"
            )
        result[row0 : row0 + rows] = raw
        print(f"    полоса {row0}:{row0 + rows} из {grid.height}")

    if result is None:
        raise RuntimeError("нарезка не дала ни одной полосы")
    return result


def _download(image, region, scale: int, retries: int = 4) -> np.ndarray:
    """Одно скачивание с повторами. Вынесено, чтобы им пользовалась и нарезка."""
    last_error: Optional[Exception] = None
    detail = ""
    for attempt in range(retries):
        try:
            url = image.getDownloadURL(
                {"region": region, "scale": scale, "crs": CRS, "format": "NPY"}
            )
            raw = urllib.request.urlopen(url, timeout=900).read()
            return np.load(io.BytesIO(raw))
        except urllib.error.HTTPError as exc:
            try:
                detail = exc.read().decode("utf-8", "replace")[:400]
            except Exception:  # noqa: BLE001
                detail = ""
            last_error = exc
            if exc.code == 400:
                break
            time.sleep(4 * (attempt + 1))
        except (urllib.error.URLError, OSError) as exc:
            last_error = exc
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

    ФОРМА СВЕРЯЕТСЯ С СЕТКОЙ ОБЛАСТИ. Здесь единственное место, где размер
    массива встречается с углами области: дальше они едут вместе как паспорт
    модели. Если они не от одного прогона, привязка становится ложью — растр
    растянется на чужой прямоугольник, и ошибка будет не видна ни на карте, ни
    в проверках, потому что все они читают ту же самую привязку.
    """
    lon_min, lat_min, lon_max, lat_max = AOI_BOUNDS
    height, width = shape
    grid = target_grid()
    if (height, width) != (grid.height, grid.width):
        raise ValueError(
            f"форма массива {height}x{width} не совпадает с сеткой области "
            f"{grid.height}x{grid.width} (TAYAZ_AOI={AOI_BOUNDS}, шаг {SCALE_M} м). "
            f"Вероятно, маски взяты от другой области: TAYAZ_AOI_NAME={AOI_NAME}, "
            f"каталог {MASK_DIR.name}."
        )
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
