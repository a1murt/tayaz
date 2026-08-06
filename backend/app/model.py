"""
Доменная логика TAYAZ: чтение артефактов подгонки и всё, что из них считается.

Приложение работает ТОЛЬКО на предвычисленных артефактах из data/out. Ни одного
обращения в Earth Engine, в Copernicus или куда-либо ещё во время работы нет —
это требование Положения хакатона (комиссия должна развернуть проект сама) и
одновременно страховка демонстрации от отсутствия интернета в зале.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline"))
from geo import grid_from_meta  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
# Тот же переключатель, что у пайплайна: приложение можно поднять на набранном
# в сторону наборе, не трогая рабочий.
OUT_DIR = Path(os.getenv("TAYAZ_OUT_DIR") or (ROOT / "data" / "out"))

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
    # Статус источника. Поле обязательное и отдаётся наружу вместе со
    # сценарием: два из трёх сценариев опираются на числа, реквизиты которых
    # (наименование документа, номер, дата, ссылка) в проекте не сверены.
    # Продукт, требующий ссылки от каждой правовой цитаты, не может подавать
    # чужой прогноз как установленный факт только потому, что тот звучит
    # официально.
    source_status: str
    # приращение уровня (метры, отрицательные) по годам
    drops: dict[int, float]


def _trend_drops(rate_m_per_year: float, until: int, base_year: int) -> dict[int, float]:
    return {y: round(-rate_m_per_year * (y - base_year), 3) for y in range(base_year, until + 1)}


# Состав артефакта: имя массива и требуемый род типа. Список задан явно, а не
# выведен из файла, — иначе проверка подтверждала бы то, что нашла.
_REQUIRED_ARRAYS = {
    "drying_level": np.floating,
    "uncertainty": np.floating,
    "fit_errors": np.integer,
    "n_valid": np.integer,
    "always_water": np.bool_,
    "always_dry": np.bool_,
}


def _check_bundle(bundle, meta: dict, name: str) -> None:
    """Сверяет состав и форму артефакта с паспортом ДО загрузки массивов.

    ЗАЧЕМ. Без этой сверки подменённый или повреждённый `fit.npz` не вызывает
    ни одной ошибки: привязка к местности берёт форму сетки из паспорта, а
    значения приходят из массива другого размера — координаты уезжают МОЛЧА.
    Для слоя, который идёт в обоснование водоохранной зоны, «незаметно
    неправильно» хуже, чем «упало».

    ПОЧЕМУ ПО ЗАГОЛОВКУ, А НЕ ПО ЗАГРУЖЕННОМУ МАССИВУ. Формат `.npz` — это zip,
    и сжатый файл в мегабайт разворачивается в гигабайты (измерено: 1,04 МБ
    даёт 1,4 ГБ в памяти). Прочитать массив, чтобы узнать его размер, значило бы
    выполнить атаку прежде, чем её обнаружить. Заголовок `.npy` несёт форму и
    тип в первых сотнях байт, до всяких данных.
    """
    expected = (int(meta["height"]), int(meta["width"]))

    for array_name, kind in _REQUIRED_ARRAYS.items():
        if array_name not in bundle:
            raise ValueError(
                f"артефакт {name} не содержит массива {array_name!r} — он повреждён "
                "или собран другой версией пайплайна"
            )
        with bundle.zip.open(f"{array_name}.npy") as handle:
            version = np.lib.format.read_magic(handle)
            shape, _, dtype = np.lib.format._read_array_header(handle, version)

        if shape != expected:
            raise ValueError(
                f"массив {array_name} имеет форму {shape}, а паспорт описывает "
                f"{expected}: артефакты рассинхронизированы, привязка к местности "
                "была бы неверной"
            )
        if not np.issubdtype(dtype, kind):
            raise ValueError(
                f"массив {array_name} имеет тип {dtype}, ожидался {kind.__name__}"
            )


class Tayaz:
    # Сколько уровней держать в кэше островов. Результат весит килобайты,
    # поэтому ограничение щедрое; важно лишь то, что оно есть.
    _ISLANDS_CACHE_MAX = 256

    def __init__(self, bundle_path: Path | None = None, meta_path: Path | None = None) -> None:
        bundle_path = bundle_path or OUT_DIR / "fit.npz"
        meta_path = meta_path or OUT_DIR / "fit_meta.json"

        if not bundle_path.exists():
            raise FileNotFoundError(
                f"нет артефакта {bundle_path}. Соберите его: make pipeline "
                "(или скачайте релиз — см. README, раздел «Данные»)"
            )

        # allow_pickle=False указан явно, хотя это и умолчание numpy с 1.16.3:
        # на повреждённом файле numpy печатает подсказку, предлагающую включить
        # небезопасную загрузку, и разработчик, чинящий падение по подсказке,
        # получил бы выполнение произвольного кода из файла, который ничем не
        # заверен. Явный аргумент — запись о намерении, чтобы его не сняли молча.
        bundle = np.load(bundle_path, allow_pickle=False)
        self.meta: dict = json.loads(meta_path.read_text(encoding="utf-8"))
        _check_bundle(bundle, self.meta, bundle_path.name)

        self.drying_level: np.ndarray = bundle["drying_level"]
        self.uncertainty: np.ndarray = bundle["uncertainty"]
        self.fit_errors: np.ndarray = bundle["fit_errors"]
        self.n_valid: np.ndarray = bundle["n_valid"]
        self.always_water: np.ndarray = bundle["always_water"]
        self.always_dry: np.ndarray = bundle["always_dry"]

        # Паспорт сборки. Его отсутствие не мешает работе, но фиксируется явно:
        # артефакт без происхождения нельзя выдавать за проверяемый результат.
        manifest_path = bundle_path.with_name(
            bundle_path.name.replace("fit", "manifest").replace(".npz", ".json")
        )
        self.manifest: dict | None = (
            json.loads(manifest_path.read_text(encoding="utf-8"))
            if manifest_path.exists()
            else None
        )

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

        # Привязка берётся из паспорта артефакта и считается через проекцию.
        # Прежняя версия интерполировала координаты линейно между углами области
        # в градусах, хотя растр построен в UTM: ошибка достигала 13 км, то есть
        # была больше размера сегмента побережья. Величины при этом оставались
        # верными, а место — нет.
        self.grid = grid_from_meta(self.meta)

        # Кэш результатов по островам: ключ — уровень в миллиметрах.
        self._islands_cache: dict[int, list[dict]] = {}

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
                source_status="собственный расчёт по ряду уровня в data/level_annual.csv",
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
                source_status=(
                    "вторичная ссылка: наименование, номер и дата документа не сверены "
                    "по первоисточнику, публикация не найдена в открытом доступе"
                ),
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
                source_status=(
                    "вторичная ссылка: авторы, название статьи и DOI не приведены; "
                    "прочие источники проекта снабжены DOI, здесь его нет"
                ),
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
    def _island_cache_get(self, key: int) -> list[dict] | None:
        return self._islands_cache.get(key)

    def _island_cache_put(self, key: int, value: list[dict]) -> None:
        # Кэшируем ГОТОВЫЙ РЕЗУЛЬТАТ (десятки словарей), а не растр меток.
        # Растр меток на сетке 2750x2960 — это 32 МБ int32 на каждый уровень;
        # прежний lru_cache(64) на растрах давал до 2 ГБ резидентной памяти и
        # укладывал контейнер. Результат весит килобайты.
        if len(self._islands_cache) >= self._ISLANDS_CACHE_MAX:
            self._islands_cache.pop(next(iter(self._islands_cache)))
        self._islands_cache[key] = value

    def islands(self, level: float) -> list[dict]:
        """Связные области суши, не соединённые с материком, на заданном уровне.

        Материком считается компонента, касающаяся края AOI и имеющая наибольшую
        площадь: суша за границей кадра заведомо продолжается.
        """
        key = int(round(level * 1000))
        cached = self._island_cache_get(key)
        if cached is not None:
            return cached

        land = ~self.water_mask(level)
        labels, count = ndimage.label(land)
        if count == 0:
            self._island_cache_put(key, [])
            return []

        sizes = np.bincount(labels.ravel())
        sizes[0] = 0

        edge = np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
        edge_labels = np.unique(edge)
        edge_labels = edge_labels[edge_labels != 0]
        mainland = int(edge_labels[np.argmax(sizes[edge_labels])]) if edge_labels.size else -1

        # Отбираем кандидатов ДО прохода по пикселям: центроиды считаются одним
        # вызовом ndimage для всего списка сразу, вместо np.where на каждый
        # остров (прежний вариант делал O(островов * пикселей) работы и на
        # расширенной сетке занимал минуты).
        min_pixels = MIN_ISLAND_KM2 / self.pixel_km2
        candidates = [
            lbl
            for lbl in range(1, count + 1)
            if lbl != mainland and sizes[lbl] >= min_pixels
        ]
        if not candidates:
            self._island_cache_put(key, [])
            return []

        centroids = ndimage.center_of_mass(land, labels, candidates)

        result = [
            {
                "id": int(lbl),
                "area_km2": round(float(sizes[lbl] * self.pixel_km2), 2),
                "centroid_px": [int(cx), int(cy)],
                "centroid_lonlat": self.pixel_to_lonlat(cx, cy),
            }
            for lbl, (cy, cx) in zip(candidates, centroids)
        ]
        result.sort(key=lambda item: -item["area_km2"])
        self._island_cache_put(key, result)
        return result

    def pixel_to_lonlat(self, x: float, y: float) -> list[float]:
        lon, lat = self.grid.pixel_to_lonlat(x, y)
        return [round(float(lon), 5), round(float(lat), 5)]

    def lonlat_to_pixel(self, lon: float, lat: float) -> tuple[int, int] | None:
        col, row = self.grid.lonlat_to_pixel(lon, lat)
        if not self.grid.contains(col, row):
            return None
        return int(col), int(row)

    # --- объекты -----------------------------------------------------------
    # Летний сезон наблюдений закрывается 15 сентября: до этой даты композит
    # текущего года собран по неполному окну и для расчёта площадей непригоден
    # (см. 04_validate.check_partial_year). Значит артефакт, не пересобранный
    # после закрытия очередного сезона, отстаёт на целый год наблюдений.
    STALE_AFTER_DAYS = 400

    def _freshness(self) -> dict:
        """Возраст набора артефактов.

        Потребитель обязан видеть его РЯДОМ С ДАННЫМИ. Продукт отдаёт
        предвычисленный снимок, и по самим числам отличить свежий набор от
        собранного два года назад нельзя: и тот и другой выглядят одинаково
        правдоподобно.
        """
        from datetime import datetime, timezone

        built = self.manifest.get("built_at_utc") if self.manifest else None
        if not built:
            return {"age_days": None, "stale": None, "freshness_note": "дата сборки неизвестна"}

        try:
            stamp = datetime.fromisoformat(built)
        except ValueError:
            return {"age_days": None, "stale": None, "freshness_note": f"дата сборки нечитаема: {built}"}

        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        age = (datetime.now(timezone.utc) - stamp).days
        stale = age > self.STALE_AFTER_DAYS

        return {
            "age_days": age,
            "stale": stale,
            "stale_after_days": self.STALE_AFTER_DAYS,
            "freshness_note": (
                "Набор артефактов не пересобирался дольше одного сезона наблюдений: "
                "летнее окно закрывается 15 сентября, и данные отстают минимум на год. "
                "Пересборка — см. docs/OPERATIONS.md."
                if stale
                else "Набор собран в пределах последнего сезона наблюдений."
            ),
        }

    def provenance(self) -> dict:
        """Происхождение артефакта в форме, пригодной для показа и ссылки."""
        if not self.manifest:
            return {
                "available": False,
                "note": (
                    "паспорт сборки отсутствует: артефакт собран версией пайплайна "
                    "без учёта происхождения, воспроизводимость не гарантирована"
                ),
            }
        return {
            "available": True,
            **self._freshness(),
            "method_version": self.manifest.get("method_version"),
            "fingerprint": self.manifest.get("fingerprint"),
            "built_at_utc": self.manifest.get("built_at_utc"),
            "git_commit": self.manifest.get("git_commit"),
            "grid": self.manifest.get("grid"),
            "input_count": len(self.manifest.get("masks", [])),
            "level_series": self.manifest.get("level_series"),
            "sources": self.manifest.get("sources"),
            "packages": self.manifest.get("packages"),
        }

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
