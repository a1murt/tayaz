"""
Тесты привязки растра к координатам.

Модуль `pipeline/geo.py` появился как исправление дефекта, который пережил
несколько прогонов незамеченным: массив приходит из Earth Engine в метрической
проекции, а координаты считались линейной интерполяцией между углами области в
градусах. Величина смещения — медиана 3,2 км, максимум 13,2 км — больше размера
сегмента побережья и в разы больше измеряемой продуктом величины.

Дефект такого рода не проявляется ни падением, ни абсурдным числом: карта
выглядит правдоподобно, просто лежит не там. Единственная защита — тест,
поэтому здесь проверяется не «функция что-то возвращает», а три конкретных
свойства: форма сетки выводится из первых принципов, преобразование обратимо,
и прежнее приближение НЕ эквивалентно нынешнему (иначе исправление было бы
косметическим и могло бы незаметно откатиться).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))

from geo import Grid, grid_from_meta  # noqa: E402

META_PATH = ROOT / "data" / "out" / "fit_meta.json"
needs_meta = pytest.mark.skipif(
    not META_PATH.exists(), reason="нет паспорта артефакта: запустите make fit"
)


@pytest.fixture(scope="module")
def meta() -> dict:
    return json.loads(META_PATH.read_text(encoding="utf-8"))


@needs_meta
def test_grid_shape_is_derived_not_copied(meta: dict) -> None:
    """Форма растра обязана выводиться из проекции, а не браться из паспорта.

    Это и есть доказательство диагноза: если бы массив лежал в градусной сетке,
    формулы округления к кратному шагу в UTM не дали бы ту же форму. Совпадение
    с точностью до пикселя означает, что модель геометрии верна.
    """
    derived = Grid(
        aoi_wgs84=meta["aoi_wgs84"],
        crs=meta["crs"],
        scale_m=meta["scale_m"],
    )
    assert derived.expected_shape() == (meta["height"], meta["width"])


@needs_meta
def test_round_trip_is_exact_to_a_fraction_of_a_pixel(meta: dict) -> None:
    """Пиксель -> координаты -> пиксель обязано возвращать исходный индекс."""
    grid = grid_from_meta(meta)
    cols = np.linspace(0, grid.width - 1, 37)
    rows = np.linspace(0, grid.height - 1, 37)
    grid_col, grid_row = np.meshgrid(cols, rows)

    lon, lat = grid.pixel_to_lonlat(grid_col.ravel(), grid_row.ravel())
    back_col, back_row = grid.lonlat_to_pixel(lon, lat)

    assert np.abs(back_col - grid_col.ravel()).max() < 1e-6
    assert np.abs(back_row - grid_row.ravel()).max() < 1e-6


@needs_meta
def test_linear_degree_binding_is_kilometres_off(meta: dict) -> None:
    """Прежнее приближение обязано расходиться с проекцией на километры.

    Тест на РАЗЛИЧИЕ, а не на совпадение. Он фиксирует, что исправление меняет
    результат по существу: если кто-нибудь вернёт интерполяцию по градусам,
    сочтя её «достаточно близкой», тест упадёт и покажет цену этой близости.
    """
    from pyproj import Geod

    grid = grid_from_meta(meta)
    box = meta["aoi_wgs84"]
    height, width = meta["height"], meta["width"]

    cols = np.linspace(0, width - 1, 41)
    rows = np.linspace(0, height - 1, 41)
    grid_col, grid_row = np.meshgrid(cols, rows)
    flat_col, flat_row = grid_col.ravel(), grid_row.ravel()

    # Прежняя (неверная) формула — линейная интерполяция в градусах.
    naive_lon = box["lon_min"] + (flat_col / width) * (box["lon_max"] - box["lon_min"])
    naive_lat = box["lat_max"] - (flat_row / height) * (box["lat_max"] - box["lat_min"])

    true_lon, true_lat = grid.pixel_to_lonlat(flat_col, flat_row)

    _, _, distance_m = Geod(ellps="WGS84").inv(naive_lon, naive_lat, true_lon, true_lat)
    distance_m = np.abs(distance_m)

    assert distance_m.max() > 10_000, (
        f"прежнее приближение расходится всего на {distance_m.max():.0f} м — "
        "либо изменилась область интереса, либо исправление потеряно"
    )
    assert np.median(distance_m) > 1_000


@needs_meta
def test_cell_ring_is_closed_and_sized_like_the_cell(meta: dict) -> None:
    """Контур ячейки замкнут и по размеру равен ячейке, а не сдвинут на неё.

    Проверяется в том числе сдвиг на полпикселя: `pixel_to_projected` отдаёт
    ЦЕНТР пикселя, поэтому контур ячейки [r0:r1, c0:c1] обязан проходить по
    краю крайних пикселей, а не по их центрам.
    """
    from pyproj import Geod

    grid = grid_from_meta(meta)
    step = 8
    r0, c0 = 1200, 1200
    ring = grid.ring_lonlat(r0, c0, r0 + step, c0 + step)

    assert ring[0] == ring[-1], "контур не замкнут"

    lons = [point[0] for point in ring]
    lats = [point[1] for point in ring]
    geod = Geod(ellps="WGS84")

    # Диагональ ячейки: сторона step пикселей по 120 м, диагональ = сторона * sqrt(2).
    _, _, diagonal = geod.inv(min(lons), min(lats), max(lons), max(lats))
    expected = step * grid.scale_m * np.sqrt(2)
    assert abs(diagonal - expected) < grid.scale_m, (
        f"диагональ ячейки {diagonal:.0f} м против ожидаемых {expected:.0f} м"
    )

    # Центр контура обязан совпасть с центром ячейки в пиксельных координатах.
    centre_lon = (min(lons) + max(lons)) / 2
    centre_lat = (min(lats) + max(lats)) / 2
    col, row = grid.lonlat_to_pixel(centre_lon, centre_lat)
    assert abs(col - (c0 + step / 2 - 0.5)) < 0.5
    assert abs(row - (r0 + step / 2 - 0.5)) < 0.5
