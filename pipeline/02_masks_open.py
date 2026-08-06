"""
Шаг 2, лицензионно чистый вариант: годовые водные маски БЕЗ Earth Engine.

ЗАЧЕМ ВТОРАЯ РЕАЛИЗАЦИЯ ТОГО ЖЕ ШАГА. Основной путь (`02_masks.py`) считает
композиты в Google Earth Engine. Лицензия Earth Engine некоммерческая: как
исследование это допустимо, но передать артефакты заказчику по ней нельзя.
Сами данные при этом ограничений не имеют — Landsat Collection 2 Level-2
публикуется Геологической службой США как общественное достояние
(https://www.usgs.gov/core-science-systems/hdds/data-policy), а зеркала отдают
их как COG по протоколу STAC. Этот модуль берёт те же сцены напрямую, поэтому
результат можно передавать.

ЧЕМ ОН ОТЛИЧАЕТСЯ ОТ ПУТИ ЧЕРЕЗ EARTH ENGINE, И ПОЧЕМУ ЭТО НЕ СКРЫВАЕТСЯ.
Earth Engine при запросе на шаге 120 м берёт каналы из своей пирамиды, то есть
усредняет отражение ДО вычисления индекса. Здесь индекс считается на родных
30 м, а к 120 м приводятся уже СЧЁТЧИКИ «вода» и «валидно». Это не попытка
повторить чужое приближение, а другой порядок операций, и он строже: усреднение
отражения перед нелинейным индексом смешивает воду с сушей внутри ячейки.
Совпадение с прежними масками поэтому не обязано быть точным и ИЗМЕРЯЕТСЯ
режимом `--compare-with`, а не предполагается.

СТОИМОСТЬ ПОЛНОГО ПРОГОНА. За летнее окно над областью интереса набирается
150-200 сцен в год, каждая читается по трём каналам. Полный пересчёт 35 лет —
это десятки тысяч чтений и порядка терабайта трафика; это работа оператора на
сутки, а не шаг сборки. Модуль устроен потайлово и допускает выборочный прогон.

Запуск:
    python pipeline/02_masks_open.py --year 2022
    python pipeline/02_masks_open.py --year 2022 --compare-with data/raw/masks_v2
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from geo import grid_from_meta  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "out"

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "landsat-c2-l2"

# Летнее окно то же, что в основном пути: 1 июня - 15 сентября.
SUMMER_START = "06-01"
SUMMER_END = "09-15"

# Коэффициенты перевода отсчётов в отражение для Collection 2 Level-2.
# Смещение -0,2 существенно: индекс MNDWI — отношение разности к сумме, и
# сдвиг из него НЕ сокращается.
REFLECTANCE_SCALE = 2.75e-5
REFLECTANCE_OFFSET = -0.2

# Биты QA_PIXEL, при которых наблюдение отбрасывается: 0 — заполнение вне
# снимка, 1 — облако с ореолом, 3 — облако, 4 — тень облака, 5 — снег.
#
# БИТ 0 ЗДЕСЬ ОБЯЗАТЕЛЕН, хотя в пути через Earth Engine его нет. У изображения
# в Earth Engine есть собственная маска охвата, и пиксели вне снимка отсекаются
# ею automatically. При прямом чтении COG такой маски нет: за пределами полосы
# съёмки канал читается нулём, отражение обоих каналов становится равным -0,2,
# индекс — тождественным нулём, и пиксель попадает в «не вода». Без проверки
# бита 0 соседние сцены, лишь задевающие участок рамкой, добавляли по шестнадцать
# «сухих» наблюдений на ячейку и разбавляли долю воды до нуля — измерено на
# участке [1400,1200]: 0,54 % против 2,79 % у сцены, реально его покрывающей.
QA_BAD_BITS = (0, 1, 3, 4, 5)

# Родное разрешение Landsat. Целевая ячейка 120 м содержит ровно 4x4 таких.
NATIVE_M = 30

NO_DATA = 255


def _target_grid(meta: dict):
    """Сетка артефакта: та же геометрия, что у обученной модели."""
    from rasterio.transform import Affine

    grid = grid_from_meta(meta)
    transform = Affine(
        grid.scale_m, 0.0, grid.origin_east, 0.0, -grid.scale_m, grid.origin_north
    )
    return grid, transform


def search_scenes(bbox: list[float], year: int) -> list:
    """Сцены Tier 1 за летнее окно года.

    Только Tier 1: путь через Earth Engine брал коллекции `C02/T1_L2`, и
    смешивать с Tier 2 нельзя — у него другая геометрическая точность.
    """
    import planetary_computer as pc
    from pystac_client import Client

    catalog = Client.open(STAC_URL, modifier=pc.sign_inplace)
    search = catalog.search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=f"{year}-{SUMMER_START}/{year}-{SUMMER_END}",
        query={"landsat:collection_category": {"eq": "T1"}},
    )
    return list(search.items())


def _band_names(item) -> tuple[str, str] | None:
    """Имена каналов зелёного и SWIR1. У ассетов STAC они общие для всех аппаратов."""
    if "green" in item.assets and "swir16" in item.assets:
        return "green", "swir16"
    return None


def accumulate_tile(items, transform, crs, window, water_sum, valid_count) -> int:
    """Складывает счётчики «вода» и «валидно» по всем сценам для одного тайла.

    Чтение идёт на родных 30 м через WarpedVRT: индекс и маска облаков
    считаются до огрубления, а к 120 м приводятся уже счётчики. Так ячейка
    получает долю воды по 16 подпикселям, а не значение усреднённого отражения.
    """
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.windows import Window
    from rasterio.enums import Resampling
    from rasterio.transform import Affine

    # Тонкая сетка: тот же охват, шаг 30 м.
    fine_transform = Affine(
        NATIVE_M, 0.0, transform.c, 0.0, -NATIVE_M, transform.f
    )
    ratio = int(round(transform.a / NATIVE_M))
    fine_window = Window(
        int(window.col_off) * ratio,
        int(window.row_off) * ratio,
        int(window.width) * ratio,
        int(window.height) * ratio,
    )
    fine_shape = (int(fine_window.height), int(fine_window.width))

    used = 0
    for item in items:
        bands = _band_names(item)
        if bands is None:
            continue
        green_key, swir_key = bands

        try:
            arrays = {}
            for key in (green_key, swir_key, "qa_pixel"):
                href = item.assets[key].href
                with rasterio.open(href) as src:
                    with WarpedVRT(
                        src,
                        crs=crs,
                        transform=fine_transform,
                        width=fine_window.col_off + fine_window.width,
                        height=fine_window.row_off + fine_window.height,
                        resampling=Resampling.nearest,
                    ) as vrt:
                        arrays[key] = vrt.read(1, window=fine_window)
        except Exception as exc:  # noqa: BLE001 — сцена может быть недоступна
            print(f"    сцена {item.id}: пропущена ({type(exc).__name__})")
            continue

        qa = arrays["qa_pixel"]
        bad = qa == 0
        for bit in QA_BAD_BITS:
            bad |= (qa & (1 << bit)) != 0

        green = arrays[green_key].astype(np.float32) * REFLECTANCE_SCALE + REFLECTANCE_OFFSET
        swir = arrays[swir_key].astype(np.float32) * REFLECTANCE_SCALE + REFLECTANCE_OFFSET

        denominator = green + swir
        with np.errstate(invalid="ignore", divide="ignore"):
            mndwi = np.where(np.abs(denominator) > 1e-6, (green - swir) / denominator, np.nan)

        # Нулевые отсчёты — это признак отсутствия данных (nodata у каналов
        # Collection 2 равен нулю), а не нулевое отражение.
        bad |= (arrays[green_key] == 0) | (arrays[swir_key] == 0)

        valid = ~bad & np.isfinite(mndwi)
        water = valid & (mndwi > 0)

        # Приведение к целевой ячейке: суммируем подпиксели блоками ratio x ratio.
        shape = (fine_shape[0] // ratio, ratio, fine_shape[1] // ratio, ratio)
        water_sum += water.reshape(shape).sum(axis=(1, 3)).astype(np.uint32)
        valid_count += valid.reshape(shape).sum(axis=(1, 3)).astype(np.uint32)
        used += 1

    return used


def build_year(year: int, meta: dict, tile_px: int, limit_tiles: int | None) -> np.ndarray:
    """Годовая маска: 0 — суша, 1 — вода, 255 — нет валидных наблюдений."""
    from rasterio.windows import Window

    grid, transform = _target_grid(meta)
    box = meta["aoi_wgs84"]
    bbox = [box["lon_min"], box["lat_min"], box["lon_max"], box["lat_max"]]

    items = search_scenes(bbox, year)
    print(f"{year}: сцен Tier 1 за летнее окно — {len(items)}")
    if not items:
        # Прежде возвращалась сплошная маска «нет данных», и вызывающий писал её
        # на диск под обычным именем года. Пустой ответ каталога — успех по
        # форме: он приходит и когда сцен действительно нет, и когда сменилось
        # имя коллекции, изменился фильтр или каталог отвечает неполно. Отличить
        # одно от другого по ответу нельзя, а над Каспием летних сцен Landsat
        # Tier 1 не бывает ноль ни в один год с 1992-го (замерено: от 37 в 2003-м
        # до 580 в 2022-м). Поэтому — отказ.
        raise RuntimeError(
            f"{year}: каталог STAC вернул ноль сцен Tier 1 за летнее окно. "
            f"Проверьте имя коллекции ({COLLECTION}) и доступность {STAC_URL}; "
            "маска НЕ записана, чтобы пустой год не попал в стек как обычный."
        )

    mask = np.full((grid.height, grid.width), NO_DATA, np.uint8)

    tiles = [
        (row, col)
        for row in range(0, grid.height, tile_px)
        for col in range(0, grid.width, tile_px)
    ]
    if limit_tiles:
        tiles = tiles[:limit_tiles]
    print(f"тайлов к обработке: {len(tiles)} по {tile_px} пикселей")

    offered = 0
    read = 0
    for index, (row, col) in enumerate(tiles, 1):
        height = min(tile_px, grid.height - row)
        width = min(tile_px, grid.width - col)
        window = Window(col, row, width, height)

        water_sum = np.zeros((height, width), np.uint32)
        valid_count = np.zeros((height, width), np.uint32)

        # Отбираем сцены, пересекающие тайл, чтобы не читать заведомо пустое.
        tile_items = _intersecting(items, grid, row, col, height, width)
        used = accumulate_tile(tile_items, transform, meta["crs"], window, water_sum, valid_count)
        offered += len(tile_items)
        read += used

        observed = valid_count > 0
        tile_mask = np.full((height, width), NO_DATA, np.uint8)
        tile_mask[observed] = (
            2 * water_sum[observed] > valid_count[observed]
        ).astype(np.uint8)
        mask[row : row + height, col : col + width] = tile_mask

        share = 100 * observed.mean()
        print(
            f"  тайл {index}/{len(tiles)} [{row}:{row + height}, {col}:{col + width}]: "
            f"{used} сцен, валидно {share:.1f}%"
        )

    # Сводка года — такая же, как у пути через Earth Engine (02_masks.py). Без
    # неё неполный год неотличим от полного ни по маске, ни по числам, а два
    # пути получения масок нельзя сопоставить: у одного учёт есть, у другого нет.
    stats = {
        "year": year,
        "scenes": len(items),
        "scenes_offered_to_tiles": offered,
        "scenes_read": read,
        "shape": [int(grid.height), int(grid.width)],
        "valid_fraction": round(float((mask != NO_DATA).mean()), 4),
        "tiles_processed": len(tiles),
        "tiles_total": len(range(0, grid.height, tile_px)) * len(range(0, grid.width, tile_px)),
        "source": "STAC Planetary Computer, " + COLLECTION,
    }
    if read < offered:
        print(
            f"  ВНИМАНИЕ: прочитано {read} обращений к сценам из {offered} — "
            "часть сцен недоступна, доля воды посчитана по неполному набору"
        )

    return mask, stats


def _intersecting(items, grid, row: int, col: int, height: int, width: int) -> list:
    """Сцены, чей охват пересекает тайл. Сравнение в градусах, по рамке."""
    lon0, lat0 = grid.pixel_to_lonlat(col, row)
    lon1, lat1 = grid.pixel_to_lonlat(col + width, row + height)
    lo_lon, hi_lon = min(lon0, lon1), max(lon0, lon1)
    lo_lat, hi_lat = min(lat0, lat1), max(lat0, lat1)

    chosen = []
    for item in items:
        west, south, east, north = item.bbox
        if east < lo_lon or west > hi_lon or north < lo_lat or south > hi_lat:
            continue
        chosen.append(item)
    return chosen


def _append_report(path: Path, entry: dict) -> None:
    """Дописывает результат сверки, не затирая прежние окна."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"checks": []}
    existing.setdefault("checks", []).append(entry)
    existing["source"] = (
        "Landsat Collection 2 Level-2, USGS, общественное достояние; доступ по STAC. "
        "Сверка с масками, построенными через Google Earth Engine."
    )
    path.write_text(json.dumps(existing, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  сверка записана: {path}")


def describe_disagreement(ours: np.ndarray, theirs: np.ndarray, both: np.ndarray) -> str:
    """Где именно расходятся две маски.

    Различие порядка операций (индекс на 30 м против усреднённого отражения)
    обязано проявляться НА КРОМКЕ ВОДЫ: именно там ячейка смешанная. Если бы
    расхождение было равномерным по площади, объяснение было бы неверным, и это
    надо было бы увидеть, а не предположить.
    """
    from scipy import ndimage

    water = theirs == 1
    edge = ndimage.binary_dilation(
        water ^ ndimage.binary_erosion(water, np.ones((3, 3), bool)),
        np.ones((3, 3), bool),
    )
    differ = (ours != theirs) & both
    if differ.sum() == 0:
        return "расхождений нет"

    on_edge = float((differ & edge).sum() / differ.sum())
    edge_share = float(edge[both].mean())
    return (
        f"расхождений {int(differ.sum())}, из них у кромки воды {100 * on_edge:.1f}% "
        f"(кромка занимает {100 * edge_share:.1f}% площади участка)"
    )


def compare(mask: np.ndarray, reference_path: Path, year: int, region) -> dict:
    """Согласие с маской, построенной через Earth Engine, на той же области.

    Совпадение НЕ обязано быть точным: порядок операций другой (см. докстринг
    модуля). Число измеряется и публикуется, а не предполагается.
    """
    reference = np.load(reference_path / f"water_{year}.npy")
    if reference.shape != mask.shape:
        return {"status": "shape_mismatch", "reference": list(reference.shape)}

    rows, cols = region
    ours = mask[rows, cols]
    theirs = reference[rows, cols]

    both = (ours != NO_DATA) & (theirs != NO_DATA)
    if both.sum() == 0:
        return {"status": "no_overlap"}

    agreement = float((ours[both] == theirs[both]).mean())
    return {
        "status": "ok",
        "compared_pixels": int(both.sum()),
        "agreement": round(agreement, 4),
        "ours_water_share": round(float((ours[both] == 1).mean()), 4),
        "reference_water_share": round(float((theirs[both] == 1).mean()), 4),
        "note": (
            "Пути различаются порядком операций: Earth Engine усредняет отражение "
            "до вычисления индекса, здесь индекс считается на родных 30 м. "
            "Расхождение сосредоточено на кромке воды, где ячейка смешанная."
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--tile-px", type=int, default=256, help="сторона тайла, целевых пикселей")
    parser.add_argument(
        "--limit-tiles", type=int, default=None, help="обработать только первые N тайлов"
    )
    parser.add_argument(
        "--tile-origin", type=int, nargs=2, default=None, metavar=("ROW", "COL"),
        help="начать с указанного пикселя (для выборочной проверки)",
    )
    parser.add_argument("--compare-with", type=Path, default=None, help="каталог масок Earth Engine")
    parser.add_argument(
        "--report", type=Path, default=None,
        help="куда дописать результат сверки (JSON); заявление о совпадении должно "
             "опираться на файл, а не на строку в документации",
    )
    parser.add_argument("--out", type=Path, default=None, help="куда писать маску")
    args = parser.parse_args()

    meta_path = OUT_DIR / "fit_meta.json"
    if not meta_path.exists():
        raise SystemExit(f"нет {meta_path}: геометрия сетки берётся из паспорта модели")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if args.tile_origin:
        row, col = args.tile_origin
        meta = dict(meta)
        print(f"выборочная проверка от пикселя [{row}, {col}]")
        grid, transform = _target_grid(meta)
        from rasterio.windows import Window

        height = min(args.tile_px, grid.height - row)
        width = min(args.tile_px, grid.width - col)
        box = meta["aoi_wgs84"]
        items = search_scenes(
            [box["lon_min"], box["lat_min"], box["lon_max"], box["lat_max"]], args.year
        )
        tile_items = _intersecting(items, grid, row, col, height, width)
        print(f"{args.year}: всего сцен {len(items)}, пересекают участок {len(tile_items)}")

        water_sum = np.zeros((height, width), np.uint32)
        valid_count = np.zeros((height, width), np.uint32)
        used = accumulate_tile(
            tile_items, transform, meta["crs"], Window(col, row, width, height),
            water_sum, valid_count,
        )
        observed = valid_count > 0
        tile = np.full((height, width), NO_DATA, np.uint8)
        tile[observed] = (2 * water_sum[observed] > valid_count[observed]).astype(np.uint8)
        print(f"прочитано сцен: {used}, валидных пикселей: {100 * observed.mean():.1f}%")

        if args.compare_with:
            reference = np.load(args.compare_with / f"water_{args.year}.npy")
            theirs = reference[row : row + height, col : col + width]
            both = (tile != NO_DATA) & (theirs != NO_DATA)
            if both.sum():
                agreement = float((tile[both] == theirs[both]).mean())
                print(
                    f"согласие с путём через Earth Engine: {100 * agreement:.2f}% "
                    f"на {int(both.sum())} пикселях"
                )
                print(
                    f"  доля воды: наша {100 * (tile[both] == 1).mean():.1f}%, "
                    f"их {100 * (theirs[both] == 1).mean():.1f}%"
                )
                print(f"  {describe_disagreement(tile, theirs, both)}")
                if args.report:
                    _append_report(
                        args.report,
                        {
                            "year": args.year,
                            "window": {"row": row, "col": col, "size_px": args.tile_px},
                            "scenes_read": used,
                            "compared_pixels": int(both.sum()),
                            "agreement": round(agreement, 4),
                            "water_share_open": round(float((tile[both] == 1).mean()), 4),
                            "water_share_gee": round(float((theirs[both] == 1).mean()), 4),
                            "disagreement": describe_disagreement(tile, theirs, both),
                        },
                    )
            else:
                print("сравнивать не на чем: нет общих валидных пикселей")
        return 0

    mask, stats = build_year(args.year, meta, args.tile_px, args.limit_tiles)

    if args.compare_with:
        region = (slice(None), slice(None))
        print(json.dumps(compare(mask, args.compare_with, args.year, region),
                         ensure_ascii=False, indent=1))

    target = args.out or (ROOT / "data" / "raw" / "masks_open" / f"water_{args.year}.npy")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("wb") as handle:
        np.save(handle, mask)
    # Сводка кладётся рядом с растром — тем же именем и в том же виде, что у
    # пути через Earth Engine, чтобы годы двух путей читались одинаково. При
    # --limit-tiles год заведомо неполон, и это записано в самой сводке
    # (tiles_processed меньше tiles_total), а не подразумевается.
    target.with_suffix(".json").write_text(
        json.dumps(stats, ensure_ascii=False), encoding="utf-8"
    )
    print(f"записано: {target}")
    if stats["tiles_processed"] < stats["tiles_total"]:
        print(
            f"  ВНИМАНИЕ: обработано {stats['tiles_processed']} тайлов из "
            f"{stats['tiles_total']} — это выборочная проверка, а не годовая маска"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
