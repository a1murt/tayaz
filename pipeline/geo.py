"""
Привязка растра к координатам.

ПОЧЕМУ ЭТОТ МОДУЛЬ СУЩЕСТВУЕТ. Earth Engine отдаёт растр в метрической проекции
(UTM зона 39N): массив покрывает ГАБАРИТ области интереса В ПРОЕКЦИИ, а не
прямоугольник в градусах. Первая версия кода переводила пиксель в широту и
долготу линейной интерполяцией между углами области в WGS-84 — то есть считала
сетку плоской в градусах.

Это давало ошибку с медианой 3,7 км и максимумом 13,4 км: больше, чем размер
сегмента побережья, и в восемнадцать раз больше самой измеряемой величины.
Четверть опубликованных сегментов не лежала на берегу. Величина при этом была
верной — неверным было место, а для слоя, который идёт в состав исходных данных
проекта, это хуже, чем неверная величина: её хотя бы видно.

Проверка, доказавшая диагноз: габарит области в UTM равен 340,1 x 359,9 км, а
растр 2836 x 3000 пикселей по 120 м — это 340,3 x 360,0 км. Совпадение габаритов
означает, что массив построен именно в проекции.

СЕТКА. Earth Engine привязывает начало отсчёта к кратному шагу сетки, поэтому
левый край округляется вниз, верхний — вверх. Формулы ниже воспроизводят форму
массива (2836 x 3000) точно, и это проверяется тестом.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from pyproj import Transformer


@lru_cache(maxsize=8)
def _transformers(crs: str) -> tuple[Transformer, Transformer]:
    forward = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    inverse = Transformer.from_crs(crs, "EPSG:4326", always_xy=True)
    return forward, inverse


class Grid:
    """Соответствие между пикселями растра и координатами на местности."""

    def __init__(
        self,
        aoi_wgs84: dict,
        crs: str,
        scale_m: float,
        shape: tuple[int, int] | None = None,
    ) -> None:
        self.crs = crs
        self.scale_m = float(scale_m)
        forward, inverse = _transformers(crs)
        self._forward, self._inverse = forward, inverse

        # Габарит области в проекции считается по сетке точек вдоль границы, а не
        # по четырём углам: край прямоугольника в градусах в проекции выгнут, и
        # экстремум лежит на стороне, а не в вершине.
        lons = np.linspace(aoi_wgs84["lon_min"], aoi_wgs84["lon_max"], 64)
        lats = np.linspace(aoi_wgs84["lat_min"], aoi_wgs84["lat_max"], 64)
        grid_lon, grid_lat = np.meshgrid(lons, lats)
        east, north = forward.transform(grid_lon.ravel(), grid_lat.ravel())

        # Привязка начала отсчёта к кратному шагу — так делает Earth Engine.
        self.origin_east = np.floor(east.min() / self.scale_m) * self.scale_m
        self.origin_north = np.ceil(north.max() / self.scale_m) * self.scale_m

        self.width = int(np.ceil((east.max() - self.origin_east) / self.scale_m))
        self.height = int(np.ceil((self.origin_north - north.min()) / self.scale_m))

        if shape is not None:
            self.height, self.width = int(shape[0]), int(shape[1])

    def expected_shape(self) -> tuple[int, int]:
        return self.height, self.width

    # --- пиксель -> координаты ---------------------------------------------
    def pixel_to_projected(self, col, row):
        """Центр пикселя в метрах проекции."""
        east = self.origin_east + (np.asarray(col, float) + 0.5) * self.scale_m
        north = self.origin_north - (np.asarray(row, float) + 0.5) * self.scale_m
        return east, north

    def pixel_to_lonlat(self, col, row):
        east, north = self.pixel_to_projected(col, row)
        lon, lat = self._inverse.transform(east, north)
        return lon, lat

    # --- координаты -> пиксель ---------------------------------------------
    def lonlat_to_pixel(self, lon, lat):
        east, north = self._forward.transform(lon, lat)
        col = (np.asarray(east, float) - self.origin_east) / self.scale_m - 0.5
        row = (self.origin_north - np.asarray(north, float)) / self.scale_m - 0.5
        return col, row

    def contains(self, col, row) -> bool:
        return 0 <= col < self.width and 0 <= row < self.height

    def ring_lonlat(self, row0: int, col0: int, row1: int, col1: int) -> list[list[float]]:
        """Замкнутый контур ячейки, покрывающей пиксели [row0:row1, col0:col1].

        Стороны ячейки в проекции прямые, а в градусах — кривые, поэтому каждая
        сторона разбивается на несколько точек: при размере ячейки в километры
        спрямление стороны даёт заметное расхождение с фактической геометрией.

        Индексы сдвигаются на полпикселя: `pixel_to_projected` возвращает ЦЕНТР
        пикселя, а границе ячейки соответствует его край. Без сдвига контур
        уезжал бы на полшага сетки (60 м) к юго-востоку — величина ниже размера
        пикселя, но систематическая, а систематику незачем оставлять там, где
        она снимается вычитанием константы.
        """
        row0, col0, row1, col1 = row0 - 0.5, col0 - 0.5, row1 - 0.5, col1 - 0.5
        steps = 4
        cols = list(np.linspace(col0, col1, steps)) + [col1] * steps + \
            list(np.linspace(col1, col0, steps)) + [col0] * steps
        rows = [row0] * steps + list(np.linspace(row0, row1, steps)) + \
            [row1] * steps + list(np.linspace(row1, row0, steps))
        lon, lat = self.pixel_to_lonlat(np.array(cols), np.array(rows))
        ring = [[round(float(x), 6), round(float(y), 6)] for x, y in zip(lon, lat)]
        ring.append(ring[0])
        return ring


def grid_from_meta(meta: dict) -> Grid:
    """Сетка по паспорту артефакта — единственный правильный источник привязки.

    Брать область интереса из переменных окружения нельзя: артефакт мог быть
    собран на другой области, и тогда привязка молча разъедется.
    """
    return Grid(
        aoi_wgs84=meta["aoi_wgs84"],
        crs=meta.get("crs", "EPSG:32639"),
        scale_m=meta.get("scale_m", 120),
        shape=(meta["height"], meta["width"]) if "height" in meta else None,
    )
