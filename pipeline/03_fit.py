"""
Шаг 3. Ядро TAYAZ: восстановление отметки осушения по каждому пикселю.

ИДЕЯ. Для каждого пикселя мелководья у нас есть 30 наблюдений вида
«в году Y пиксель был водой / сушей» и известный уровень моря этого года,
усреднённый по тому же летнему окну, что и маска. Вероятность быть водой монотонно растёт с уровнем моря: чем выше
море, тем больше шанс, что данная точка дна под водой. Значит по каждому
пикселю можно подогнать монотонную функцию P(вода | уровень) и найти уровень,
при котором она пересекает 0,5. Этот уровень и есть отметка осушения пикселя.

ЭТО НЕ ГЛУБИНА, и разница здесь не терминологическая. Отметка равна уровню моря
в момент осушения, значит она не может быть ниже минимума наблюдённого ряда, —
а вода стоит ниже этого минимума по определению. Положительный запас глубины не
может быть выдан ни в одном пикселе ни при каком доразвитии метода. Прежняя
редакция этого докстринга называла отметку «глубиной в шкале уровня моря», и
формулировка расходилась с арифметикой собственного оценщика.

ОЦЕНИВАТЕЛЬ. Для бинарных наблюдений изотоническая регрессия с последующим
порогом 0,5 сводится к поиску одной точки переключения: сортируем наблюдения по
уровню и ищем разрез k, минимизирующий число несогласованных наблюдений

    ошибки(k) = (сколько «вода» среди k самых НИЗКИХ уровней)
              + (сколько «суша» среди остальных)

Это оценка максимального правдоподобия для монотонной ступени, она считается
кумулятивными суммами и векторизуется сразу по всем 8,5 млн пикселей.
Отметка осушения — середина между соседними уровнями на разрезе.

НЕОПРЕДЕЛЁННОСТЬ. Берём все разрезы, дающие ошибку не более (минимум + 1), и
возвращаем полуширину охваченного ими диапазона уровней. Это честная ширина
полосы, внутри которой данные не различают положение отметки. Карта
неопределённости выкладывается РЯДОМ с картой отметок, а не прячется.

ЧЕГО ЭТОТ МЕТОД НЕ ДЕЛАЕТ. Он не заменяет промерную съёмку и не даёт отметок
ниже наблюдённого диапазона уровня. Пиксели, которые были водой во все годы,
помечаются как «глубже наблюдённого» — про них известно только то, что их
отметка ниже минимального наблюдённого уровня.

Запуск:  python pipeline/03_fit.py
         python pipeline/03_fit.py --holdout 1998 2006 2012 2017 2021
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gee_common as G  # noqa: E402
from fitting import fit_drying_level  # noqa: E402
from provenance import METHOD_VERSION, build_manifest  # noqa: E402

# Каталог масок задаётся один раз рядом с областью интереса (gee_common).
MASK_DIR = G.MASK_DIR
NODATA = 255


def load_levels(training_only: bool = True) -> dict[int, float]:
    path = G.ROOT / "data" / "level_annual.csv"
    levels: dict[int, float] = {}
    with path.open(encoding="utf-8") as handle:
        rows = [line for line in handle if not line.startswith("#")]
    for row in csv.DictReader(rows):
        if training_only and row["used_for_training"] != "1":
            continue
        levels[int(row["year"])] = float(row["level_m"])
    return levels


def load_stack(years: list[int]) -> np.ndarray:
    """Стек масок (n_years, H, W) uint8, значения 0/1/255."""
    arrays = []
    for year in years:
        path = MASK_DIR / f"water_{year}.npy"
        if not path.exists():
            raise FileNotFoundError(f"нет маски за {year}: сначала запустите 02_masks.py")
        arrays.append(np.load(path))
    shapes = {a.shape for a in arrays}
    if len(shapes) != 1:
        raise ValueError(f"маски разной формы: {shapes}")
    # Сверка с сеткой области — здесь, а не только при записи паспорта: иначе
    # несовпадение всплывёт после нескольких минут подгонки, уже потратив их.
    G.grid_meta(arrays[0].shape)
    return np.stack(arrays)


# Доля наблюдённой площади, ниже которой год считается не «редким», а
# несостоявшимся. Порог намеренно грубый: он отделяет отказ экспорта от бедных
# данных, а не выбирает, какие годы хороши. Самый тонкий реальный год — 2003 —
# даёт 71,8%, то есть до порога ему далеко.
MIN_YEAR_COVERAGE = 0.10


def audit_year_coverage(stack: np.ndarray, years: list[int]) -> dict[str, float]:
    """Сколько площади наблюдено в каждом обучающем году.

    ЗАЧЕМ. Маска без единого наблюдения — сплошной 255 — загружается и
    складывается в стек как любая другая, а оценщик просто не засчитает по ней
    ни одного наблюдения. Отказ экспорта выглядел бы как год, в котором «нигде
    ничего не видно»: подгонка прошла бы, паспорт назвал бы год обучающим,
    поддержка оценки молча уменьшилась бы. Это тот же случай, что пустой ответ
    зеркала Overpass, — успех по форме при отсутствии содержания.

    Годы, различающиеся втрое по числу сцен, паспорт перечисляет одинаково,
    поэтому доля наблюдённой площади по каждому году кладётся в паспорт: без
    неё 2003-й (37 сцен, четверть летнего окна отсутствует) неотличим от
    2022-го (580 сцен).
    """
    coverage = {year: float((stack[index] != NODATA).mean()) for index, year in enumerate(years)}

    empty = {year: share for year, share in coverage.items() if share < MIN_YEAR_COVERAGE}
    if empty:
        listed = ", ".join(f"{year} — {100 * share:.1f}%" for year, share in sorted(empty.items()))
        raise SystemExit(
            f"год без наблюдений в обучении: {listed}. Порог {100 * MIN_YEAR_COVERAGE:.0f}%.\n"
            "Это отказ получения маски, а не редкие данные: перекачайте год "
            "(02_masks.py --years ГГГГ --force) или исключите его из ряда уровней."
        )

    thinnest = sorted(coverage.items(), key=lambda pair: pair[1])[:3]
    print(
        "  наблюдено площади, самые тонкие годы: "
        + ", ".join(f"{year} {100 * share:.1f}%" for year, share in thinnest)
    )
    return {str(year): round(share, 4) for year, share in coverage.items()}


def restrict_to_the_sea(result: dict, years: list[int], levels_all: dict[int, float]) -> int:
    """Снимает отметку с пикселей, не связанных с морем. Возвращает их число.

    ЗАЧЕМ. Посылка метода — «пиксель осушается, когда падает уровень МОРЯ».
    Для замкнутого сора или озера она неверна: его наполнение определяется
    осадками и стоком, а связи с Каспием у него нет. Отметка осушения в шкале
    уровня моря для такого пикселя не значит ничего, но выглядит точно так же,
    как настоящая.

    На прежней области это почти не проявлялось: она охватывала узкую полосу
    побережья. На области, покрывающей всё побережье, измерено, что **22,6%**
    разрешённых пикселей оторваны от моря (874 134 пикселя, 12 588 км²) — то
    есть почти четверть «восстановленной поверхности» составили бы солончаки,
    поданные как обнажившееся дно.

    КРИТЕРИЙ. Берётся маска года с наивысшим уровнем — при нём море занимало
    наибольшую площадь, — и в ней ищется связная область воды, содержащая море.
    Пиксель принадлежит осушенной полосе Каспия, если лежал внутри неё. Всё
    остальное снимается с учёта, а не помечается флагом: величина, лишённая
    смысла, не должна доезжать до потребителя даже с оговоркой.
    """
    from scipy import ndimage

    reference_year = max(years, key=lambda y: levels_all[y])
    path = MASK_DIR / f"water_{reference_year}.npy"
    if not path.exists():
        print(f"  маски опорного года {reference_year} нет — связность не проверена")
        return 0

    water = np.load(path) == 1
    labels, count = ndimage.label(water)
    if count == 0:
        return 0

    # Море — крупнейшая связная область воды в год наивысшего уровня.
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    sea_label = int(sizes.argmax())
    sea = labels == sea_label

    # Полоса осушения примыкает к морю снаружи, поэтому область слегка
    # расширяется: пиксель, обнажившийся у самой кромки, соседствует с морем,
    # но в маску опорного года мог не попасть из-за шумоподавления.
    sea = ndimage.binary_dilation(sea, np.ones((3, 3), bool), iterations=2)

    resolved = np.isfinite(result["drying_level"])
    detached = resolved & ~sea
    result["drying_level"][detached] = np.nan
    result["uncertainty"][detached] = np.nan

    print(
        f"  связность с морем (по маске {reference_year} года): снято "
        f"{int(detached.sum()):,} пикселей = {detached.sum() * (G.SCALE_M/1000)**2:,.0f} км², "
        f"это {100 * detached.sum() / max(resolved.sum(), 1):.1f}% разрешённых"
    )
    return int(detached.sum())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--holdout",
        type=int,
        nargs="*",
        default=[],
        help="годы, исключаемые из обучения (для проверки на шаге 4)",
    )
    parser.add_argument("--suffix", default="", help="суффикс имён выходных файлов")
    args = parser.parse_args()

    levels_all = load_levels()
    years = sorted(y for y in levels_all if y not in args.holdout)
    if args.holdout:
        print(f"исключены из обучения: {sorted(args.holdout)}")
    print(f"годов в обучении: {len(years)} ({years[0]}..{years[-1]})")

    started = time.time()
    stack = load_stack(years)
    print(f"стек загружен: {stack.shape}, {stack.nbytes / 1e6:.0f} МБ")
    coverage = audit_year_coverage(stack, years)

    levels = np.array([levels_all[y] for y in years])
    result = fit_drying_level(stack, levels)
    print(f"подгонка заняла {time.time() - started:.1f} с")

    detached = restrict_to_the_sea(result, years, levels_all)

    G.OUT_DIR.mkdir(parents=True, exist_ok=True)
    suffix = args.suffix
    # Один сжатый архив вместо четырёх .npy: это тот артефакт, который лежит
    # в репозитории и который читает бэкенд. NaN-полей много, сжатие даёт
    # кратный выигрыш и укладывает нас в лимит на размер репозитория.
    np.savez_compressed(
        G.OUT_DIR / f"fit{suffix}.npz",
        drying_level=result["drying_level"],
        uncertainty=result["uncertainty"],
        fit_errors=result["fit_errors"],
        n_valid=result["n_valid"],
        always_water=result["always_water"],
        always_dry=result["always_dry"],
        levels_sorted=result["levels_sorted"],
        tolerance_delta=result["tolerance_delta"],
    )

    drying = result["drying_level"]
    resolved = np.isfinite(drying)
    total = drying.size

    meta = G.grid_meta(drying.shape)
    meta.update(
        {
            "training_years": years,
            "training_levels": [round(float(levels_all[y]), 3) for y in years],
            # Доля наблюдённой площади по каждому обучающему году: без неё год с
            # 37 сценами и год с 580 перечислены в паспорте одинаково.
            "training_year_valid_fraction": coverage,
            "holdout_years": sorted(args.holdout),
            "level_min": float(levels.min()),
            "level_max": float(levels.max()),
            "pixel_area_km2": (G.SCALE_M / 1000) ** 2,
            "resolved_pixels": int(resolved.sum()),
            "resolved_fraction": round(float(resolved.mean()), 4),
            "always_water_fraction": round(float(result["always_water"].mean()), 4),
            "always_dry_fraction": round(float(result["always_dry"].mean()), 4),
            "unreliable_fraction": round(float(result["unreliable"].mean()), 4),
            "median_uncertainty_m": round(float(np.nanmedian(result["uncertainty"])), 3),
            # Пиксели, снятые с учёта как не связанные с морем. Число хранится:
            # без него нельзя отличить область, где сушь измерена, от области,
            # где она отброшена.
            "detached_from_sea_pixels": detached,
            # Уровень доверия интервала отметки объявлен явно. У прежнего
            # правила «минимум плюс одна ошибка» уровня не было вовсе, а ширина
            # полосы не зависела от качества подгонки.
            "uncertainty_confidence": result["confidence"],
            "uncertainty_method": (
                "профиль числа несогласованных лет; добавка к минимуму выведена из "
                "вероятности разорения случайного блуждания и зависит от доли "
                "ошибок у самого пикселя. Полоса строится по наблюдённым уровням, "
                "поэтому включает дискретность ряда и не может обратиться в ноль. "
                "Предполагаются независимые ошибки; в действительности они "
                "коррелированы, поэтому фактическое покрытие ниже объявленного."
            ),
            "source": {
                "masks": "Landsat C2 L2 (LT05/LE07/LC08/LC09), MNDWI>0, летняя медиана",
                "levels": "DAHITI satellite altimetry, Schwatke et al. 2015",
            },
        }
    )
    # Паспорт сборки: из каких именно файлов, какой версией методики и когда
    # получен артефакт. Без него опубликованные числа невоспроизводимы.
    manifest = build_manifest(
        mask_paths=[MASK_DIR / f"water_{year}.npy" for year in years],
        level_csv=G.ROOT / "data" / "level_annual.csv",
        aoi=G.AOI_BOUNDS,
        scale_m=G.SCALE_M,
        crs=G.CRS,
        training_years=years,
        extra={"holdout_years": sorted(args.holdout)},
    )
    (G.OUT_DIR / f"manifest{suffix}.json").write_text(
        json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    meta["method_version"] = METHOD_VERSION
    meta["fingerprint"] = manifest["fingerprint"]
    meta["built_at_utc"] = manifest["built_at_utc"]

    (G.OUT_DIR / f"fit_meta{suffix}.json").write_text(
        json.dumps(meta, indent=1, ensure_ascii=False), encoding="utf-8"
    )

    print(f"отпечаток входов: {manifest['fingerprint'][:16]}, методика {METHOD_VERSION}")

    area_resolved = resolved.sum() * meta["pixel_area_km2"]
    print(f"\nразрешено отметок: {resolved.sum():,} пикселей "
          f"({100 * resolved.mean():.1f}% AOI, {area_resolved:,.0f} км²)")
    print(f"  всегда вода (глубже наблюдённого): {100 * result['always_water'].mean():.1f}%")
    print(f"  всегда суша (выше наблюдённого):   {100 * result['always_dry'].mean():.1f}%")
    print(f"  немонотонные/ненадёжные:           {100 * result['unreliable'].mean():.1f}%")
    print(f"  медианная неопределённость:        {np.nanmedian(result['uncertainty']):.3f} м")
    print(f"\nдиапазон отметок: {np.nanmin(drying):.2f} .. {np.nanmax(drying):.2f} м (шкала DAHITI)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
