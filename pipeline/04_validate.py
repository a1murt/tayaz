"""
Шаг 4. Проверка модели. Это главный аргумент проекта.

Модель, восстанавливающая данные, обязана быть фальсифицируемой. Мы проверяем её
тремя независимыми способами, и все три числа выкладываем публично — включая те,
которые нам невыгодны.

ПРОВЕРКА 1 — отложенные годы. Пять лет полностью исключаются из обучения, модель
по оставшимся предсказывает положение уреза в эти годы, и мы измеряем СРЕДНЕЕ
СМЕЩЕНИЕ УРЕЗА В МЕТРАХ. Метрика в метрах, а не в процентах пикселей: её можно
сопоставить с реальным отступлением берега на 30-40 км.

ПРОВЕРКА 2 — независимый источник масок. Наши маски посчитаны по Landsat
индексом MNDWI. JRC Global Surface Water (Pekel et al., Nature, 2016) считает
воду другим алгоритмом, другой командой, по другой методике. Сравниваем на годах
перекрытия: если наши маски систематически расходятся с JRC, метод плохой.

ПРОВЕРКА 3 — сравнение с открытой батиметрией ETOPO1 (NOAA NCEI), в которую
включены промеры Caspian Environment Programme. Датумы разные, поэтому
сравнивается СТРУКТУРА: ранговая корреляция и систематическое смещение.
Утверждение «открытой батиметрии Каспия не существует» неверно — она существует,
но грубая; наш вклад в том, что мы даём 120 м там, где ETOPO1 даёт ~1,8 км.

Запуск:  python pipeline/04_validate.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gee_common as G  # noqa: E402
from fitting import fit_drying_level, shoreline_displacement_m, water_at  # noqa: E402

sys.path.insert(0, str(G.ROOT / "pipeline"))
_fit_module = __import__("03_fit")
load_levels = _fit_module.load_levels
load_stack = _fit_module.load_stack
# Каталог масок берём ИЗ шага обучения, а не собираем заново: иначе проверка
# читала маски одной области, а обученная модель приходила из другой, и
# несовпадение геометрии всплывало только в момент индексации.
MASK_DIR = _fit_module.MASK_DIR

# Пять лет, равномерно разнесённых по диапазону уровня, чтобы проверка не
# сводилась к одному концу шкалы.
HOLDOUT_YEARS = [1998, 2006, 2012, 2017, 2021]


def check_holdout(levels_all: dict[int, float]) -> dict:
    train_years = sorted(y for y in levels_all if y not in HOLDOUT_YEARS)
    print(f"переобучение без {HOLDOUT_YEARS}: {len(train_years)} лет")

    stack = load_stack(train_years)
    levels = np.array([levels_all[y] for y in train_years])
    fit = fit_drying_level(stack, levels)
    del stack

    per_year = []
    for year in HOLDOUT_YEARS:
        observed_raw = np.load(MASK_DIR / f"water_{year}.npy")
        valid = observed_raw != 255
        observed = observed_raw == 1

        predicted = water_at(fit["drying_level"], fit["always_water"], levels_all[year])

        agreement = float((predicted[valid] == observed[valid]).mean())
        displacement = shoreline_displacement_m(predicted, observed, valid, G.SCALE_M)

        per_year.append(
            {
                "year": year,
                "level_m": round(levels_all[year], 3),
                "pixel_agreement": round(agreement, 4),
                "mean_shoreline_displacement_m": round(displacement, 1),
            }
        )
        print(
            f"  {year} (уровень {levels_all[year]:+.2f} м): совпадение "
            f"{100 * agreement:.2f}%, смещение уреза {displacement:.0f} м"
        )

    return {
        "holdout_years": HOLDOUT_YEARS,
        "training_years_count": len(train_years),
        "per_year": per_year,
        "mean_agreement": round(float(np.mean([r["pixel_agreement"] for r in per_year])), 4),
        "mean_displacement_m": round(
            float(np.mean([r["mean_shoreline_displacement_m"] for r in per_year])), 1
        ),
        "pixel_size_m": G.SCALE_M,
    }


def check_against_jrc(years: list[int]) -> dict:
    """Сравнение наших масок с независимой классификацией JRC GSW."""
    import ee

    G.init_ee()
    results = []
    for year in years:
        path = MASK_DIR / f"water_{year}.npy"
        if not path.exists():
            continue
        ours_raw = np.load(path)

        image = (
            ee.ImageCollection("JRC/GSW1_4/YearlyHistory")
            .filter(ee.Filter.eq("year", year))
            .first()
            .select("waterClass")
            .toUint8()
        )
        array = G.fetch_array(image)
        jrc = array["waterClass"] if array.dtype.names else array

        # JRC: 0 = нет данных, 1 = не вода, 2 = сезонная вода, 3 = постоянная.
        # Сравниваем только там, где ОБА источника что-то знают.
        both = (ours_raw != 255) & (jrc != 0)
        ours_water = ours_raw == 1
        jrc_water = jrc >= 2

        agreement = float((ours_water[both] == jrc_water[both]).mean())
        results.append(
            {
                "year": year,
                "comparable_fraction": round(float(both.mean()), 4),
                "agreement": round(agreement, 4),
            }
        )
        print(
            f"  {year}: сравнимо {100 * both.mean():.1f}% площади, "
            f"согласие с JRC {100 * agreement:.2f}%"
        )

    return {
        "source": "JRC/GSW1_4/YearlyHistory (Pekel et al., Nature, 2016)",
        "per_year": results,
        "mean_agreement": round(float(np.mean([r["agreement"] for r in results])), 4)
        if results
        else None,
    }


def check_against_etopo(drying: np.ndarray) -> dict:
    """Сравнение структуры восстановленной поверхности с ETOPO1."""
    import ee

    G.init_ee()
    etopo = ee.Image("NOAA/NGDC/ETOPO1").select("bedrock").rename("depth")
    array = G.fetch_array(etopo)
    depth = (array["depth"] if array.dtype.names else array).astype(np.float64)

    if depth.shape != drying.shape:
        return {"status": "shape_mismatch", "etopo_shape": list(depth.shape)}

    mask = np.isfinite(drying) & np.isfinite(depth)
    if mask.sum() < 1000:
        return {"status": "too_few_points", "points": int(mask.sum())}

    ours = drying[mask].astype(np.float64)
    theirs = depth[mask]

    pearson = float(np.corrcoef(ours, theirs)[0, 1])
    ours_rank = np.argsort(np.argsort(ours))
    theirs_rank = np.argsort(np.argsort(theirs))
    spearman = float(np.corrcoef(ours_rank, theirs_rank)[0, 1])
    offset = float(np.median(ours - theirs))

    # Отдельно — сравнение там, где ETOPO ВООБЩЕ ЧТО-ТО ЗНАЕТ о мелководье.
    # Его разрешение около 1,8 км, и вдоль узкого южного шельфа ячейка
    # усредняет глубокое море: измерено, что в добавленной части области её
    # медиана равна -162 м там, где наша полоса лежит на -27. Сравнение нашей
    # отметки с такой ячейкой не проверяет ничего, а в общем числе это
    # растворяется. Поэтому рядом считается ограниченная версия — по пикселям,
    # где ETOPO сам сообщает о мелководье.
    shallow = mask & (depth > -60) & (depth < 20)
    restricted = None
    if shallow.sum() >= 1000:
        so, st = drying[shallow].astype(np.float64), depth[shallow]
        restricted = {
            "points": int(shallow.sum()),
            "share_of_all": round(float(shallow.sum() / mask.sum()), 4),
            "pearson": round(float(np.corrcoef(so, st)[0, 1]), 4),
            "spearman": round(
                float(np.corrcoef(np.argsort(np.argsort(so)), np.argsort(np.argsort(st)))[0, 1]), 4
            ),
            "median_offset_m": round(float(np.median(so - st)), 3),
            "note": (
                "Только пиксели, где ETOPO сообщает отметку между -60 и +20 м, то есть "
                "где его ячейка описывает мелководье, а не усреднённую глубину. "
                "Сравнение с ячейкой, показывающей -162 м там, где наша полоса лежит "
                "на -27, не проверяет ничего."
            ),
        }
        print(
            f"  из них там, где ETOPO знает о мелководье: {shallow.sum():,} "
            f"({100 * shallow.sum() / mask.sum():.0f}%), Спирмен "
            f"{restricted['spearman']:.3f}, смещение {restricted['median_offset_m']:+.2f} м"
        )

    print(
        f"  точек сравнения: {mask.sum():,}; Пирсон {pearson:.3f}; "
        f"Спирмен {spearman:.3f}; медианное смещение {offset:+.2f} м"
    )
    return {
        "status": "ok",
        "shallow_only": restricted,
        "source": "NOAA/NGDC/ETOPO1 bedrock (включает промеры Caspian Environment Programme)",
        "points": int(mask.sum()),
        "pearson": round(pearson, 4),
        "spearman": round(spearman, 4),
        "median_offset_m": round(offset, 3),
        "note": (
            "Датумы ETOPO1 и DAHITI различаются, поэтому значим не сдвиг, а согласованность "
            "структуры. Разрешение ETOPO1 около 1,8 км против 120 м у TAYAZ."
        ),
    }


def check_hypsometry(levels_all: dict[int, float]) -> dict:
    """Сходится ли измеренная кривая «площадь суши от уровня» с самими масками.

    Проверка 1 смотрит на положение уреза, а эта — на интегральную величину,
    которой мы отвечаем на вопрос о будущем (см. docs/DECISIONS.md, D-09).
    Если модель систематически завышает или занижает прирост суши, доверять
    экстраполяции кривой нельзя.

    ВАЖНО: годы, для которых нет альтиметрии, сюда не входят. Отдельно
    исключается текущий год: его летний композит собран по неполному сезону и
    даёт смещённую оценку площади (см. поле partial_year_warning).
    """
    bundle = np.load(G.OUT_DIR / "fit.npz")
    drying = bundle["drying_level"]
    always_water = bundle["always_water"]
    pixel_km2 = (G.SCALE_M / 1000) ** 2

    # Сравнение ведётся ТОЛЬКО по пикселям, валидным во ВСЕ годы окна.
    # Прежний вариант считал долю суши среди валидных и приводил её к полной
    # площади области: при разной валидности по годам (в 1993 невалидны 1,1%
    # площади, в 2022 — ноль) это давало ложное расхождение. На общих пикселях
    # переоценка прироста падает со 119% до 109% — то есть половина «ошибки
    # модели» была дефектом самой проверки.
    common_valid = None
    available = []
    for year in sorted(levels_all):
        path = MASK_DIR / f"water_{year}.npy"
        if not path.exists():
            continue
        mask = np.load(path)
        valid = mask != 255
        common_valid = valid if common_valid is None else (common_valid & valid)
        available.append((year, mask))

    if common_valid is None:
        return {"status": "no_masks"}

    rows = []
    for year, mask in available:
        observed = float((mask[common_valid] == 0).sum()) * pixel_km2
        predicted = float(
            (~water_at(drying, always_water, levels_all[year]))[common_valid].sum() * pixel_km2
        )
        rows.append(
            {
                "year": year,
                "level_m": round(levels_all[year], 3),
                "observed_land_km2": round(observed, 1),
                "modelled_land_km2": round(predicted, 1),
            }
        )

    first, last = rows[0], rows[-1]
    observed_growth = last["observed_land_km2"] - first["observed_land_km2"]
    modelled_growth = last["modelled_land_km2"] - first["modelled_land_km2"]
    ratio = modelled_growth / observed_growth if observed_growth else None

    print(
        f"  прирост суши {first['year']}→{last['year']}: "
        f"наблюдено {observed_growth:+.0f} км², модель {modelled_growth:+.0f} км² "
        f"({100 * ratio:.0f}% от наблюдённого)"
    )

    return {
        "per_year": rows,
        "observed_growth_km2": round(observed_growth, 1),
        "modelled_growth_km2": round(modelled_growth, 1),
        "ratio": round(ratio, 3) if ratio else None,
        "common_valid_fraction": round(float(common_valid.mean()), 4),
        "note": (
            "Сравниваются приращения площади, а не абсолютные значения: у маски и у "
            "модели разные определения «суши» вне разрешённой полосы. Учитываются "
            "только пиксели, валидные во все годы окна."
        ),
    }


def check_partial_year(levels_all: dict[int, float]) -> dict:
    """Диагностика: годы вне альтиметрического ряда и текущий неполный сезон.

    Обнаружено при прогоне: площадь суши по маске 2026 года на 1518 км² МЕНЬШЕ,
    чем в 2025-м, хотя море продолжает падать. Причина не в модели, а в данных:
    летнее окно composite'а — с 1 июня по 15 сентября, а 2026 год ещё не
    закончился, поэтому композит собран по неполному сезону и смещён.

    Вывод, зафиксированный в коде, а не только на словах: маски текущего года
    пригодны для показа береговой линии, но НЕ пригодны для расчёта площадей и
    не должны попадать ни в обучение, ни в проверки.
    """
    rows = []
    pixel_km2 = (G.SCALE_M / 1000) ** 2
    for year in sorted(int(p.stem.split("_")[1]) for p in MASK_DIR.glob("water_*.npy")):
        if year in levels_all:
            continue
        mask = np.load(MASK_DIR / f"water_{year}.npy")
        valid = mask != 255
        rows.append(
            {
                "year": year,
                "observed_land_km2": round(float((mask[valid] == 0).mean()) * mask.size * pixel_km2, 1),
                "has_altimetry": False,
            }
        )
    for row in rows:
        print(f"  {row['year']}: суша {row['observed_land_km2']:.0f} км², альтиметрии нет")

    return {
        "years_without_altimetry": rows,
        "excluded_from_training": True,
        "partial_year_warning": (
            "Композит текущего года собирается по неполному летнему сезону и даёт "
            "смещённую площадь: у маски 2026 года суша на 1518 км² меньше, чем у "
            "2025-го, при продолжающемся падении уровня. Такие маски пригодны для "
            "показа береговой линии, но не для расчёта площадей."
        ),
    }


def main() -> int:
    levels_all = load_levels()
    report: dict = {"generated_by": "pipeline/04_validate.py"}

    print("ПРОВЕРКА 1 — отложенные годы")
    started = time.time()
    report["holdout"] = check_holdout(levels_all)
    print(f"  готово за {time.time() - started:.0f} с\n")

    print("ПРОВЕРКА 2 — независимые маски JRC Global Surface Water")
    try:
        report["jrc_cross_check"] = check_against_jrc([2000, 2010, 2015, 2021])
    except Exception as exc:  # noqa: BLE001
        print(f"  недоступно: {exc}")
        report["jrc_cross_check"] = {"status": "unavailable", "reason": str(exc)}
    print()

    print("ПРОВЕРКА 3 — открытая батиметрия ETOPO1")
    try:
        bundle = np.load(G.OUT_DIR / "fit.npz")
        report["etopo_comparison"] = check_against_etopo(bundle["drying_level"])
    except Exception as exc:  # noqa: BLE001
        print(f"  недоступно: {exc}")
        report["etopo_comparison"] = {"status": "unavailable", "reason": str(exc)}

    print("\nПРОВЕРКА 4 — согласованность кривой «площадь суши от уровня»")
    report["hypsometry_check"] = check_hypsometry(levels_all)

    print("\nДИАГНОСТИКА — годы без альтиметрии и неполный текущий сезон")
    report["years_without_altimetry"] = check_partial_year(levels_all)

    target = G.OUT_DIR / "validation.json"
    target.write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"\nотчёт записан: {target}")

    holdout = report["holdout"]
    print(
        f"ИТОГ: среднее смещение уреза на отложенных годах "
        f"{holdout['mean_displacement_m']} м при размере пикселя {G.SCALE_M} м"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
