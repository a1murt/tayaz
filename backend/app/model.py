"""
Доменная логика TAYAZ: чтение артефактов подгонки и всё, что из них считается.

Приложение работает ТОЛЬКО на предвычисленных артефактах из data/out. Ни одного
обращения в Earth Engine, в Copernicus или куда-либо ещё во время работы нет —
это требование Положения хакатона (комиссия должна развернуть проект сама) и
одновременно страховка демонстрации от отсутствия интернета в зале.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "out"

# Минимальная площадь связной области суши, чтобы считать её островом, км².
# Всё мельче — шум классификации и отдельные банки.
MIN_ISLAND_KM2 = 0.5


@dataclass(frozen=True)
class Scenario:
    """Сценарий падения уровня.

    Сценарии задаются ПРИРАЩЕНИЕМ от последнего наблюдённого года, а не
    абсолютной отметкой: у альтиметрии DAHITI и у Балтийской системы высот,
    в которой публикуются казахстанские прогнозы, разные датумы, и складывать
    их напрямую нельзя. Приращение от датума не зависит.
    """

    key: str
    title: str
    description: str
    source: str
    # приращение уровня (метры, отрицательные) по годам
    drops: dict[int, float]


def _trend_drops(rate_m_per_year: float, until: int, base_year: int) -> dict[int, float]:
    return {y: round(-rate_m_per_year * (y - base_year), 3) for y in range(base_year, until + 1)}


class Tayaz:
    def __init__(self, bundle_path: Path | None = None, meta_path: Path | None = None) -> None:
        bundle_path = bundle_path or OUT_DIR / "fit.npz"
        meta_path = meta_path or OUT_DIR / "fit_meta.json"

        if not bundle_path.exists():
            raise FileNotFoundError(
                f"нет артефакта {bundle_path}. Соберите его: make pipeline "
                "(или скачайте релиз — см. README, раздел «Данные»)"
            )

        bundle = np.load(bundle_path)
        self.drying_level: np.ndarray = bundle["drying_level"]
        self.uncertainty: np.ndarray = bundle["uncertainty"]
        self.fit_errors: np.ndarray = bundle["fit_errors"]
        self.n_valid: np.ndarray = bundle["n_valid"]
        self.always_water: np.ndarray = bundle["always_water"]
        self.always_dry: np.ndarray = bundle["always_dry"]
        self.meta: dict = json.loads(meta_path.read_text(encoding="utf-8"))

        self.level_min = float(self.meta["level_min"])
        self.level_max = float(self.meta["level_max"])

        # Базовый уровень — это уровень ПОСЛЕДНЕГО обучающего года, а не минимум
        # ряда. Сейчас они совпадают (уровень падает монотонно), но опираться на
        # совпадение нельзя: смысл базы — «где море стоит сегодня».
        years = list(self.meta["training_years"])
        levels = list(self.meta.get("training_levels") or [])
        self.base_year = int(max(years))
        if levels and len(levels) == len(years):
            self.base_level = float(levels[years.index(self.base_year)])
        else:
            self.base_level = self.level_min

        self.pixel_km2 = float(self.meta["pixel_area_km2"])

        self._resolved = np.isfinite(self.drying_level)

    # --- сценарии ----------------------------------------------------------
    def scenarios(self) -> list[Scenario]:
        base = self.base_year
        return [
            Scenario(
                key="trend5",
                title="Тренд последних 5 лет",
                description=(
                    "Линейная экстраполяция скорости падения, наблюдённой альтиметрией "
                    "за последние пять лет ряда."
                ),
                source="DAHITI 2019-2023, расчёт TAYAZ",
                drops=_trend_drops(self._recent_rate(), 2050, base),
            ),
            Scenario(
                key="kazhydromet",
                title="Официальный прогноз РК",
                description=(
                    "Казгидромет и Минэкологии РК: до -30,2 м к 2030 году и до -33 м "
                    "к 2050 году в Балтийской системе высот. Здесь используется "
                    "приращение относительно 2025 года (-29,21 м по данным правительства РК), "
                    "то есть -1,0 м к 2030 и -3,8 м к 2050."
                ),
                source="Казгидромет / Минэкологии РК, 2026",
                drops=self._interpolate_drops({base: 0.0, 2030: -1.0, 2050: -3.8}),
            ),
            Scenario(
                key="cmip6_ssp245",
                title="CMIP6, сценарий SSP245",
                description=(
                    "Communications Earth & Environment (2023): падение примерно на 8 м "
                    "(диапазон 2-15 м) к концу века при умеренном сценарии выбросов."
                ),
                source="Nature Portfolio, Comms Earth & Environment, 2023",
                drops=self._interpolate_drops({base: 0.0, 2100: -8.0}),
            ),
        ]

    def _recent_rate(self) -> float:
        """Скорость падения по последним 5 годам обучающего ряда, м/год."""
        years = sorted(self.meta["training_years"])[-5:]
        levels = sorted(self.meta.get("training_levels", []))
        if len(levels) >= 5:
            span = levels[0] - levels[-1]
        else:
            # запасной путь: весь наблюдённый диапазон на длину ряда
            span = self.level_max - self.level_min
            return round(span / max(1, len(self.meta["training_years"]) - 1), 4)
        return round(abs(span) / max(1, years[-1] - years[0]), 4)

    @staticmethod
    def _interpolate_drops(anchors: dict[int, float]) -> dict[int, float]:
        years = sorted(anchors)
        out: dict[int, float] = {}
        for left, right in zip(years, years[1:]):
            for year in range(left, right + 1):
                weight = (year - left) / (right - left)
                out[year] = round(
                    anchors[left] + weight * (anchors[right] - anchors[left]), 3
                )
        return out

    def level_for(self, scenario_key: str, year: int) -> float | None:
        for scenario in self.scenarios():
            if scenario.key != scenario_key:
                continue
            if year not in scenario.drops:
                return None
            return round(self.base_level + scenario.drops[year], 3)
        return None

    def year_for_level(self, scenario_key: str, level: float) -> int | None:
        """Первый год, в котором уровень опускается до заданной отметки."""
        for scenario in self.scenarios():
            if scenario.key != scenario_key:
                continue
            for year in sorted(scenario.drops):
                if self.base_level + scenario.drops[year] <= level + self.LEVEL_EPS:
                    return year
        return None

    # --- геометрия ---------------------------------------------------------
    def water_mask(self, level: float) -> np.ndarray:
        """Булева маска воды при заданном уровне.

        Пиксель под водой, если уровень моря выше его отметки осушения.
        Пиксели «всегда вода» остаются водой: про них известно лишь то, что их
        отметка ниже наблюдённого диапазона.
        """
        water = np.zeros(self.drying_level.shape, dtype=bool)
        water[self._resolved] = self.drying_level[self._resolved] < level
        water |= self.always_water
        return water

    def water_area_km2(self, level: float) -> float:
        return float(self.water_mask(level).sum() * self.pixel_km2)

    def area_change_km2(self, level: float) -> float:
        """Изменение площади суши относительно последнего наблюдённого года.

        Положительное значение — суша прибавилась (уровень ниже базового),
        отрицательное — море стояло выше базового, то есть это взгляд в прошлое.
        """
        return round(self.water_area_km2(self.base_level) - self.water_area_km2(level), 1)

    # Ползунок в интерфейсе округляет уровень до сантиметра, поэтому базовый
    # уровень приходит как -28.33 против точного -28.326 и без допуска попадал
    # бы в «экстраполяцию» прямо на старте.
    LEVEL_EPS = 0.01

    def is_extrapolation(self, level: float) -> bool:
        """Ниже наблюдённого диапазона модель экстраполирует, и это надо показывать."""
        return level < self.level_min - self.LEVEL_EPS

    def hypsometry(self, steps: int = 40) -> dict:
        """Кривая «площадь суши как функция уровня» внутри наблюдённого диапазона.

        Это главный измеренный результат и одновременно ответ на вопрос о будущем.

        Прямо предсказать, ЧТО осушится при уровне ниже наблюдённого, модель не
        может: такие пиксели были водой все годы, их отметка ниже разрешаемого
        диапазона, и присваивать им глубину было бы выдумкой. Но СКОЛЬКО площади
        обнажается на каждый метр падения — величина измеренная, и её
        одномерная зависимость от уровня продолжается вперёд куда надёжнее, чем
        двумерный рельеф. Экстраполяция помечается явным флагом.
        """
        levels = np.linspace(self.level_max, self.level_min, steps)
        curve = []
        for level in levels:
            curve.append(
                {
                    "level": round(float(level), 3),
                    "land_km2": round(
                        float((~self.water_mask(float(level))).sum() * self.pixel_km2), 1
                    ),
                }
            )

        # Скорость обнажения на нижней трети наблюдённого диапазона: именно она
        # характерна для сегодняшнего мелководья, а не средняя за весь ряд.
        tail = curve[-max(3, steps // 3) :]
        d_level = tail[0]["level"] - tail[-1]["level"]
        d_area = tail[-1]["land_km2"] - tail[0]["land_km2"]
        rate = round(d_area / d_level, 1) if d_level else None

        return {
            "curve": curve,
            "observed_range": [self.level_min, self.level_max],
            "km2_per_metre_recent": rate,
            "note": (
                "Кривая измерена внутри наблюдённого диапазона уровня. Продолжение "
                "за его пределы — экстраполяция одномерной зависимости, а не карта: "
                "какие именно участки обнажатся ниже наблюдённого, модель не знает."
            ),
        }

    # --- острова -----------------------------------------------------------
    @lru_cache(maxsize=64)
    def _land_labels(self, level_key: int):
        level = level_key / 1000.0
        land = ~self.water_mask(level)
        labels, count = ndimage.label(land)
        return labels, count

    def islands(self, level: float) -> list[dict]:
        """Связные области суши, не соединённые с материком, на заданном уровне.

        Материком считается компонента, касающаяся края AOI и имеющая
        наибольшую площадь: суша за границей кадра заведомо продолжается.
        """
        labels, count = self._land_labels(int(round(level * 1000)))
        if count == 0:
            return []

        sizes = np.bincount(labels.ravel())
        sizes[0] = 0

        edge = np.concatenate(
            [labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]]
        )
        edge_labels = set(np.unique(edge)) - {0}
        mainland = max(edge_labels, key=lambda lbl: sizes[lbl]) if edge_labels else None

        result = []
        for label in range(1, count + 1):
            if label == mainland:
                continue
            area = float(sizes[label] * self.pixel_km2)
            if area < MIN_ISLAND_KM2:
                continue
            ys, xs = np.where(labels == label)
            result.append(
                {
                    "id": int(label),
                    "area_km2": round(area, 2),
                    "centroid_px": [int(xs.mean()), int(ys.mean())],
                    "centroid_lonlat": self.pixel_to_lonlat(xs.mean(), ys.mean()),
                }
            )
        result.sort(key=lambda item: -item["area_km2"])
        return result

    def pixel_to_lonlat(self, x: float, y: float) -> list[float]:
        """Приблизительный перевод пикселя в WGS-84 по углам AOI.

        Растр посчитан в UTM 39N, а привязка на веб-карте делается по четырём
        углам AOI. На размере кадра расхождение проекций даёт доли пикселя и
        для планировочной задачи несущественно; точная привязка лежит в
        fit_meta.json (crs + scale_m).
        """
        box = self.meta["aoi_wgs84"]
        height, width = self.drying_level.shape
        lon = box["lon_min"] + (x / width) * (box["lon_max"] - box["lon_min"])
        lat = box["lat_max"] - (y / height) * (box["lat_max"] - box["lat_min"])
        return [round(lon, 5), round(lat, 5)]

    def lonlat_to_pixel(self, lon: float, lat: float) -> tuple[int, int] | None:
        box = self.meta["aoi_wgs84"]
        height, width = self.drying_level.shape
        x = (lon - box["lon_min"]) / (box["lon_max"] - box["lon_min"]) * width
        y = (box["lat_max"] - lat) / (box["lat_max"] - box["lat_min"]) * height
        if not (0 <= x < width and 0 <= y < height):
            return None
        return int(x), int(y)

    # --- объекты -----------------------------------------------------------
    def probe(self, lon: float, lat: float) -> dict:
        """Что модель знает про конкретную точку."""
        pixel = self.lonlat_to_pixel(lon, lat)
        if pixel is None:
            return {"status": "outside_aoi"}
        x, y = pixel

        if self.always_water[y, x]:
            return {
                "status": "deeper_than_observed",
                "note": (
                    f"точка была под водой во все {len(self.meta['training_years'])} лет; "
                    f"её отметка ниже {self.level_min:.2f} м, точнее сказать нельзя"
                ),
            }
        if self.always_dry[y, x]:
            return {
                "status": "above_observed",
                "note": f"точка была сушей во все годы; её отметка выше {self.level_max:.2f} м",
            }
        if not self._resolved[y, x]:
            return {
                "status": "unresolved",
                "note": "наблюдения по этой точке немонотонны или их слишком мало",
            }

        return {
            "status": "resolved",
            "drying_level_m": round(float(self.drying_level[y, x]), 3),
            "uncertainty_m": round(float(self.uncertainty[y, x]), 3),
            "fit_errors": int(self.fit_errors[y, x]),
            "n_valid_years": int(self.n_valid[y, x]),
        }
