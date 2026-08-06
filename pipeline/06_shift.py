"""
Шаг 6. Измеренное смещение береговой линии по сегментам побережья.

ЭТО ЯДРО ПРОДУКТА.

ЗАЧЕМ. Правила установления водоохранных зон и полос (приказ Министра водных
ресурсов и ирригации РК от 09.06.2025 № 120-НҚ) требуют, чтобы обследования
проводились «с учетом прогноза изменения береговой линии водных объектов»
(п. 8), а в составе исходных данных по морю — «динамика изменения берега
(абразионные и аккумулятивные процессы)» (п. 9 пп. 2). Взять эту динамику
проектной организации негде: на осушенном дне съёмок нет, действующая
картооснова издана в 1992-2009 годах. Мы её измеряем по спутниковым наблюдениям.

ПОЧЕМУ СМЕЩЕНИЕ, А НЕ ОТМЕТКА. Ни один нормативный акт не называет высотную
систему для отметки минус 27 метров, а численного соотношения между Балтийской
системой и шкалой альтиметрии для казахстанского побережья в открытых
источниках нет. В РАЗНОСТИ двух положений уреза датум сокращается тождественно,
поэтому смещение измеримо честно, а абсолютная отметка — нет.

КАК СЧИТАЕТСЯ (вторая редакция метода; первая была отвергнута аудитом).

Первая редакция делила площадь появившейся суши на длину береговой линии
сегмента. Проверка на искусственных геометриях показала, что оценщик верен
только для берега, идущего по осям сетки: на берегу под 45 градусов он занижает
в 1,6 раза, на пилообразном — в 3 раза, при россыпи островков — в 8 раз.
Причина строго геометрическая: длина считалась числом переходов между
пикселями и для наклонной линии завышена в корень из двух, а завышенный
знаменатель делит результат. Вдобавок длина «берега» скакала между годами с
8 до 20 тысяч километров — это счётчик спекла, а не берег. И первая точка ряда
была тождественно нулевой по построению, неся при этом максимальный рычаг в
методе наименьших квадратов: её удаление уменьшало результат вдвое.

Действующая редакция измеряет то же самое напрямую и без знаменателя.
Берётся ОПОРНАЯ береговая линия — маска года с наивысшим уровнем моря за весь
ряд. Строится карта расстояний от неё внутрь бывшей акватории. Для каждого года
окна берутся пиксели текущего уреза и по ним считается медиана расстояния до
опорной линии. Это прямая мера того, насколько линия ушла, она не зависит ни от
изрезанности берега, ни от длины сегмента, и даёт настоящее наблюдение в каждом
году, включая первый.

Наклон ряда таких расстояний по годам — скорость отступания; десятилетнее
смещение — наклон, умноженный на длину окна в годах (не на условные десять:
при окне в девять лет умножение на десять было бы экстраполяцией).

Запуск:  python pipeline/06_shift.py
         python pipeline/06_shift.py --window 10 --segment-km 5
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
from scipy import ndimage
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gee_common as G  # noqa: E402
from country import attribute as attribute_country  # noqa: E402
from geo import grid_from_meta  # noqa: E402
from provenance import METHOD_VERSION  # noqa: E402

MASK_DIR = (
    Path(os.environ["TAYAZ_MASK_DIR"])
    if os.getenv("TAYAZ_MASK_DIR")
    else G.RAW_DIR / f"masks_{os.getenv('TAYAZ_AOI_NAME', 'v2')}"
)

# Связные пятна воды и суши мельче этого числа пикселей считаются шумом
# классификации и убираются перед измерением. При 120 м это участок 0,43 км²:
# меньше самой мелкой реальной лагуны, но достаточно, чтобы срезать спекл,
# который раздувал длину берега в 2,5 раза между соседними годами.
MIN_BLOB_PIXELS = 30

# Минимум пикселей уреза в сегменте за год, иначе медиана расстояния неустойчива.
MIN_BOUNDARY_PIXELS = 12

# Минимум лет с данными в окне, иначе тренд не строится.
MIN_YEARS_IN_WINDOW = 6

# Доля устойчиво глубокой воды, которую год вправе назвать сушей. Выше —
# классификация в этом году отказала, и год не используется.
#
# ОТКУДА ПРОВЕРКА. Поверхностное отражение Landsat Collection 2 Level-2 не
# валидировано над водой, и USGS об этом предупреждает. Над глубокой прозрачной
# водой атмосферная коррекция иногда даёт SWIR, почти равный зелёному
# (измерено в Среднем Каспии 2024 года: 0,0150 против 0,0151), и тогда MNDWI
# около нуля, а порог по нулю перестаёт различать воду и сушу. На мутном
# мелководье севера этого не бывает: там зелёный канал высокий.
#
# Измерено по ряду: 1992-2012 дают 0,0-0,6%, 2013-2023 от 0,4 до 3,4%, а
# 2024 — 13,5%, 2025 — 9,2%, 2026 — 19,4%. Порог 6% разделяет эти группы с
# двукратным запасом в обе стороны.
MAX_DEEP_WATER_AS_LAND = 0.06

# Доля сегмента, на которой опорный год допустимо достраивать. Опорная линия
# задаёт начало отсчёта для всей величины: если её положение выведено, а не
# наблюдено, на четверти площади и более, число опирается на догадку.
MAX_REFERENCE_GAP = 0.25


def load_levels() -> dict[int, float]:
    path = G.ROOT / "data" / "level_annual.csv"
    rows = [l for l in path.read_text(encoding="utf-8").splitlines() if not l.startswith("#")]
    return {
        int(r["year"]): float(r["level_m"])
        for r in csv.DictReader(rows)
        if r["used_for_training"] == "1"
    }


def fill_gaps(raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Заполняет «нет наблюдений» классом ближайшего наблюдённого пикселя.

    ЗАЧЕМ. Прежде код трактовал код 255 как сушу — с оговоркой «только для
    геометрии уреза». На прежней области это сходило с рук: покрытие было
    98,9%, дыры мелкие, и шумоподавление их съедало. На области, покрывающей
    всё побережье, у опорного 1995 года без наблюдений 6,6% площади, и внутри
    моря лежит пятно в 775 км², плюс ещё 137 пятен крупнее порога подавления.

    Каждое такое пятно становилось ЛОЖНОЙ СУШЕЙ. Карта расстояний считает
    расстояние до ближайшей не-воды, поэтому вокруг ложного острова расстояние
    обнулялось, и отступление берега рядом с ним читалось как нулевое —
    молча, без единого признака в данных.

    Заполнение по ближайшему наблюдённому — это ВЫВОД, а не наблюдение,
    поэтому доля заполненного возвращается вторым значением и попадает в
    свойства сегмента: потребитель обязан видеть, на чём стоит величина.
    """
    gap = raw == 255
    if not gap.any():
        return raw == 1, gap

    # Индексы ближайшего валидного пикселя: расстояние считается по инверсии
    # маски пропусков, а вернувшиеся индексы указывают, откуда брать класс.
    _, indices = ndimage.distance_transform_edt(gap, return_indices=True)
    filled = raw.copy()
    filled[gap] = raw[tuple(index[gap] for index in indices)]
    return filled == 1, gap


def denoise(water: np.ndarray) -> np.ndarray:
    """Убирает мелкие пятна воды и суши.

    Спекл классификации сидит ровно на урезе и портит и положение линии, и
    любые измерения вдоль неё. Убираем симметрично: сначала мелкие «озёра» на
    суше, затем мелкие «острова» в воде.
    """
    cleaned = water.copy()
    for target in (True, False):
        labels, count = ndimage.label(cleaned == target)
        if count == 0:
            continue
        sizes = np.bincount(labels.ravel())
        small = np.isin(labels, np.flatnonzero(sizes < MIN_BLOB_PIXELS))
        small &= labels > 0
        cleaned[small] = not target
    return cleaned


def waterline(water: np.ndarray) -> np.ndarray:
    """Пиксели воды, граничащие с сушей, — текущий урез."""
    eroded = ndimage.binary_erosion(water, structure=np.ones((3, 3), bool), border_value=1)
    return water & ~eroded


def deep_water_reliability(years: list[int]) -> dict[int, float]:
    """Доля устойчиво глубокой воды, которую каждый год назвал сушей.

    Устойчиво глубокой считается вода, наблюдавшаяся водой не менее чем в 90%
    лет с данными. Такой пиксель не осушается ни при каком уровне: если год
    называет его сушей, это отказ классификации, а не измерение.

    Проверка нужна именно на расширенной области. Прежняя охватывала мутное
    мелководье севера, где зелёный канал высокий и MNDWI устойчив; глубокая
    прозрачная вода юга — тот случай, где поверхностное отражение Landsat не
    валидировано и коррекция иногда отказывает.
    """
    total = None
    water = None
    for year in years:
        raw = load_mask(year)
        if raw is None:
            continue
        valid = (raw != 255).astype(np.uint16)
        wet = (raw == 1).astype(np.uint16)
        total = valid if total is None else total + valid
        water = wet if water is None else water + wet

    if total is None:
        return {}
    with np.errstate(invalid="ignore", divide="ignore"):
        share = np.where(total > 0, water / np.maximum(total, 1), 0.0)
    deep = share >= 0.90
    if not deep.any():
        return {}

    out = {}
    for year in years:
        raw = load_mask(year)
        if raw is None:
            continue
        sub = raw[deep]
        seen = sub != 255
        out[year] = float((sub[seen] == 0).mean()) if seen.any() else 1.0
    return out


def load_mask(year: int) -> np.ndarray | None:
    path = MASK_DIR / f"water_{year}.npy"
    if not path.exists():
        return None
    raw = np.load(path)
    # Пиксели без наблюдений трактуем как сушу только для геометрии уреза;
    # доля таких пикселей контролируется отдельно и год с большим пропуском
    # в измерение не идёт.
    return raw


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=10, help="длина окна в годах")
    parser.add_argument("--segment-km", type=float, default=5.0, help="сторона сегмента, км")
    parser.add_argument(
        "--min-valid", type=float, default=0.85, help="минимальная доля валидных пикселей года"
    )
    args = parser.parse_args()

    levels = load_levels()
    all_years = sorted(levels)
    window_years = [y for y in all_years if y >= all_years[-1] - args.window + 1]

    # Опорная линия — год наивысшего уровня за ВЕСЬ ряд, а не начало окна.
    # Так каждый год окна даёт настоящее ненулевое наблюдение, и первая точка
    # перестаёт быть тождественным нулём с максимальным рычагом.
    reference_year = max(all_years, key=lambda y: levels[y])

    meta_path = G.OUT_DIR / "fit_meta.json"
    if not meta_path.exists():
        raise SystemExit("нет data/out/fit_meta.json — сначала запустите 03_fit.py")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    grid = grid_from_meta(meta)

    reference_raw = load_mask(reference_year)
    if reference_raw is None:
        raise SystemExit(f"нет маски опорного года {reference_year}")
    if reference_raw.shape != (meta["height"], meta["width"]):
        raise SystemExit(
            f"геометрия масок {reference_raw.shape} не совпадает с паспортом модели "
            f"{(meta['height'], meta['width'])}"
        )

    reference_water_raw, reference_gap = fill_gaps(reference_raw)
    reference_water = denoise(reference_water_raw)
    print(
        f"опорный год {reference_year} (уровень {levels[reference_year]:+.3f} м), "
        f"без наблюдений {100 * reference_gap.mean():.2f}% площади — заполнено "
        "по ближайшему наблюдённому"
    )

    # Карта расстояний от опорного уреза внутрь бывшей акватории.
    distance_from_reference = ndimage.distance_transform_edt(
        reference_water, sampling=G.SCALE_M
    )

    reliability = deep_water_reliability(sorted(levels) + [
        y for y in sorted(int(p.stem.split("_")[1]) for p in MASK_DIR.glob("water_*.npy"))
        if y not in levels
    ])
    unreliable = {y for y, v in reliability.items() if v > MAX_DEEP_WATER_AS_LAND}
    if unreliable:
        print(
            "годы с отказом классификации над глубокой водой (исключены): "
            + ", ".join(f"{y} ({100 * reliability[y]:.1f}%)" for y in sorted(unreliable))
        )

    years, boundaries = [], {}
    for year in window_years:
        raw = load_mask(year)
        if raw is None:
            continue
        if year in unreliable:
            print(f"  {year}: пропущен, классификация над глубокой водой отказала")
            continue
        valid_share = float((raw != 255).mean())
        if valid_share < args.min_valid:
            print(f"  {year}: пропущен, валидных пикселей {100 * valid_share:.1f}%")
            continue
        water, _ = fill_gaps(raw)
        boundaries[year] = waterline(denoise(water))
        years.append(year)

    if len(years) < MIN_YEARS_IN_WINDOW:
        raise SystemExit(f"лет с данными {len(years)}, нужно минимум {MIN_YEARS_IN_WINDOW}")
    print(f"окно: {years[0]}..{years[-1]}, лет с данными {len(years)}")

    height, width = reference_water.shape
    step = max(1, int(round(args.segment_km * 1000 / G.SCALE_M)))
    span_years = years[-1] - years[0]
    print(f"сегмент {args.segment_km} км = {step} пикселей; пролёт ряда {span_years} лет")

    features = []
    for row0 in range(0, height - step + 1, step):
        for col0 in range(0, width - step + 1, step):
            sl = (slice(row0, row0 + step), slice(col0, col0 + step))

            xs, ys, counts = [], [], []
            for year in years:
                line = boundaries[year][sl]
                if line.sum() < MIN_BOUNDARY_PIXELS:
                    continue
                xs.append(year)
                ys.append(float(np.median(distance_from_reference[sl][line])))
                counts.append(int(line.sum()))

            if len(xs) < MIN_YEARS_IN_WINDOW:
                continue

            xs_a, ys_a = np.array(xs, float), np.array(ys, float)
            n = len(xs_a)
            x_mean = xs_a.mean()
            sxx = float(((xs_a - x_mean) ** 2).sum())
            if sxx <= 0:
                continue
            slope = float(((xs_a - x_mean) * (ys_a - ys_a.mean())).sum() / sxx)
            residuals = ys_a - (slope * (xs_a - x_mean) + ys_a.mean())
            residual_var = float((residuals ** 2).sum() / (n - 2))
            slope_se = math.sqrt(max(residual_var, 0.0) / sxx)

            # Умножаем на фактический пролёт ряда, а не на условные десять лет:
            # при окне в девять лет десятикратный множитель был бы
            # экстраполяцией за пределы наблюдений.
            shift = slope * span_years
            # Квантиль Стьюдента, а не 1,96: при девяти-десяти точках нормальное
            # приближение занижает интервал на 18-42 процента.
            t_quantile = float(stats.t.ppf(0.975, df=n - 2))
            shift_ci = t_quantile * slope_se * span_years

            centre_lon, centre_lat = grid.pixel_to_lonlat(col0 + step / 2, row0 + step / 2)

            segment_size_m = step * G.SCALE_M
            # Доля сегмента, где опорный год пришлось достраивать. Величина
            # сегмента опирается на положение опорной линии, и если она в
            # значительной части выведена, а не наблюдена, это обязано быть
            # видно рядом с числом.
            gap_share = float(reference_gap[sl].mean())
            nearest_country, country_confident = attribute_country(centre_lon, centre_lat)
            in_kz = bool(nearest_country[0] == "Kazakhstan")

            # Сегмент у КРАЯ РАСТРА измерен по неполным данным, и это не мелочь.
            # Расстояние до опорной линии считается преобразованием расстояний
            # внутри массива: для пикселя у границы ближайшая суша 1995 года
            # может лежать ЗА пределами области, и тогда берётся более далёкая
            # внутренняя — величина завышается. Плюс сам берег в таком сегменте
            # срезан границей, и медиана считается по обрубку.
            #
            # Граница области — прямоугольник в градусах, а растр лежит в UTM,
            # поэтому проверяется положение в СЕТКЕ, а не в широте с долготой:
            # края растра и края прямоугольника — разные линии.
            # Отнесение к стране. Область — прямоугольник, и на расширенной
            # редакции в него попадает чужой берег: туркменский и залив
            # Кара-Богаз-Гол. Публиковать по ним измерения нельзя, и дело не в
            # качестве чисел: вся правовая рамка продукта казахстанская, а
            # Правила № 120-НҚ к берегу Туркменистана не применяются.
            #
            # Отнесение идёт по БЛИЖАЙШЕЙ суше, а не по близости суши
            # Казахстана. Контур LSIB — суша, море в него не входит, поэтому у
            # уреза, отступившего на десятки километров, «расстояние до суши
            # Казахстана» велико: проверка на близость отбрасывала как чужой
            # именно Северный Култук с максимальным измеренным отступлением.

            at_grid_edge = (
                row0 == 0
                or col0 == 0
                or row0 + 2 * step > height
                or col0 + 2 * step > width
            )
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [
                            grid.ring_lonlat(row0, col0, row0 + step, col0 + step)
                        ],
                    },
                    "properties": {
                        "shift_m": round(shift, 1),
                        "shift_ci95_m": round(shift_ci, 1),
                        "span_years": span_years,
                        "rate_m_per_year": round(slope, 2),
                        "years": n,
                        "year_from": int(xs[0]),
                        "year_to": int(xs[-1]),
                        "boundary_px_median": int(np.median(counts)),
                        "centroid": [round(float(centre_lon), 5), round(float(centre_lat), 5)],
                        "significant": bool(abs(shift) > shift_ci > 0),
                        # Смещение, превышающее размер сегмента, измерено на
                        # геометрии, вышедшей за его пределы, и как «смещение
                        # внутри сегмента» смысла не имеет.
                        "exceeds_segment": bool(abs(shift) > segment_size_m),
                        "at_grid_edge": bool(at_grid_edge),
                        "reference_gap_share": round(gap_share, 4),
                        "in_kazakhstan": in_kz,
                        "nearest_country": str(nearest_country[0]),
                        # Неуверенное отнесение — участок у стыка границ, где
                        # вторая страна почти так же близка. Морских границ
                        # секторов Каспия в открытых наборах нет, и приписывать
                        # такой участок одной стороне было бы домыслом.
                        "country_confident": bool(country_confident[0]),
                    },
                }
            )

    usable = [
        f for f in features
        if f["properties"]["significant"]
        and not f["properties"]["exceeds_segment"]
        and not f["properties"]["at_grid_edge"]
        and f["properties"]["in_kazakhstan"]
        and f["properties"]["reference_gap_share"] <= MAX_REFERENCE_GAP
    ]
    shifts = np.array([f["properties"]["shift_m"] for f in usable]) if usable else np.array([])

    # ПОЛНОЕ отступление от опорного года до последнего — величина другого рода,
    # чем тренд по окну выше, и считается отдельно именно поэтому. Тренд отвечает
    # на вопрос «с какой скоростью берег уходит СЕЙЧАС», а эта величина — на
    # вопрос «насколько он ушёл ВСЕГО», и только её можно сопоставлять с
    # публикациями, где отступление в Северном Каспии оценено в 30-40 км.
    #
    # Сопоставление с чужой оценкой — единственная в проекте проверка против
    # внешнего измерения ГОРИЗОНТАЛЬНОЙ величины, поэтому число обязано быть
    # воспроизводимым из артефакта, а не приводиться в тексте по памяти.
    # Считается до ДВУХ разных лет, и это не избыточность. Ряд уровня кончается
    # 2022 годом, поэтому всё, что опирается на уровень, обязано остановиться
    # там же. Но расстояние между двумя урезами — величина чисто геометрическая:
    # альтиметрия для неё не нужна вовсе. Значит, ограничивать сопоставление с
    # публикациями 2022 годом было бы искусственным занижением, и последний
    # ПОЛНЫЙ год масок берётся вторым ориентиром. Текущий год исключён: его
    # композит собран по неполному сезону (см. 04_validate.check_partial_year).
    # Целевых лет НЕСКОЛЬКО, и это не избыточность. Доля воды по годам не
    # монотонна, хотя многолетний тренд уровня направлен вниз: Северный Каспий
    # мелкий, и сток Урала со сгонно-нагонными колебаниями двигает урез на
    # километры независимо от тренда. Измерено на области v2: 43,5 % воды в
    # 2022 году, 44,7 % в 2023-м, 40,0 % в 2024-м, 41,0 % в 2025-м.
    #
    # Поэтому отступление, посчитанное до ОДНОГО года, зависит от того, какой
    # год выбран: p90 даёт 41,6 км по 2022-му и 26,7 км по 2025-му. Публиковать
    # одно такое число как устойчивую характеристику нельзя, и вместо него
    # считается ряд по годам, а в сводку идёт его разброс.
    mask_years = sorted(
        int(path.stem.split("_")[1]) for path in MASK_DIR.glob("water_*.npy")
    )
    complete = [y for y in mask_years if y < date.today().year]
    targets = sorted(y for y in complete if y >= years[0] and y not in unreliable)

    retreat_stats = []
    for target in targets:
        raw = load_mask(target)
        if raw is None:
            continue
        line = waterline(denoise(raw == 1))
        values = distance_from_reference[line]
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        retreat_stats.append(
            {
                "from_year": reference_year,
                "to_year": target,
                "has_altimetry": target in levels,
                "coastline_pixels": int(line.sum()),
                "median_km": round(float(np.median(values)) / 1000, 2),
                "p90_km": round(float(np.percentile(values, 90)) / 1000, 2),
                "max_km": round(float(values.max()) / 1000, 2),
            }
        )
        print(
            f"полное отступление {reference_year}->{target}: медиана "
            f"{retreat_stats[-1]['median_km']} км, p90 {retreat_stats[-1]['p90_km']} км, "
            f"максимум {retreat_stats[-1]['max_km']} км"
        )

    summary = {
        "method_version": METHOD_VERSION,
        "estimator": "median distance from reference waterline",
        "reference_year": reference_year,
        "reference_level_m": round(levels[reference_year], 3),
        "window_years": [years[0], years[-1]],
        "span_years": span_years,
        "segment_km": args.segment_km,
        "segments_total": len(features),
        "segments_significant": sum(1 for f in features if f["properties"]["significant"]),
        "segments_exceeding_cell": sum(1 for f in features if f["properties"]["exceeds_segment"]),
        "segments_at_grid_edge": sum(1 for f in features if f["properties"]["at_grid_edge"]),
        "segments_reference_gap": sum(
            1 for f in features if f["properties"]["reference_gap_share"] > MAX_REFERENCE_GAP
        ),
        "segments_outside_kazakhstan": sum(
            1 for f in features if not f["properties"]["in_kazakhstan"]
        ),
        "segments_country_ambiguous": sum(
            1 for f in features if not f["properties"]["country_confident"]
        ),
        "segments_usable": len(usable),
        "coverage_note": (
            "Сегменты у края расчётной сетки исключены из сводных чисел: там берег "
            "срезан границей области, а расстояние до опорной линии считается до "
            "ближайшей суши ВНУТРИ массива и потому завышено. Они остаются в слое с "
            "признаком at_grid_edge, чтобы их было видно, но измерением не считаются. "
            "Сегменты, у которых ближайшая суша принадлежит не Казахстану, в сводные "
            "числа тоже не входят: "
            "область — прямоугольник, и в неё попадает чужой берег, к которому "
            "казахстанская правовая рамка продукта неприменима. Отнесение идёт по "
            "близости суши Казахстана (data/kazakhstan_aoi.geojson) и морских "
            "границ секторов Каспия не определяет — их задают соглашения по "
            "срединной линии, и в открытых наборах их нет."
        ),
        "shift_median_m": round(float(np.median(shifts)), 1) if shifts.size else None,
        "shift_p90_m": round(float(np.percentile(shifts, 90)), 1) if shifts.size else None,
        "shift_max_m": round(float(shifts.max()), 1) if shifts.size else None,
        "deep_water_reliability": {
            "max_deep_water_as_land": MAX_DEEP_WATER_AS_LAND,
            "per_year": {str(y): round(v, 4) for y, v in sorted(reliability.items())},
            "excluded_years": sorted(unreliable),
            "note": (
                "Доля устойчиво глубокой воды, которую год назвал сушей. Поверхностное "
                "отражение Landsat Collection 2 Level-2 не валидировано над водой, и над "
                "глубокой прозрачной водой атмосферная коррекция иногда даёт SWIR, почти "
                "равный зелёному; тогда MNDWI около нуля и порог перестаёт различать воду "
                "и сушу. Годы выше порога из измерения исключены."
            ),
        },
        "retreat_since_reference": {
            "per_target_year": retreat_stats,
            "p90_km_range": (
                [
                    min(r["p90_km"] for r in retreat_stats),
                    max(r["p90_km"] for r in retreat_stats),
                ]
                if retreat_stats
                else None
            ),
            "median_km_range": (
                [
                    min(r["median_km"] for r in retreat_stats),
                    max(r["median_km"] for r in retreat_stats),
                ]
                if retreat_stats
                else None
            ),
            "not_monotone": (
                "Ряд по годам НЕ монотонен, хотя многолетний тренд уровня направлен "
                "вниз: Северный Каспий мелкий, и сток Урала со сгонно-нагонными "
                "колебаниями двигает урез на километры независимо от тренда. Поэтому "
                "отступление до одного выбранного года — не характеристика явления, "
                "а характеристика этого года; сопоставлять с публикациями следует "
                "разброс, а не точку."
            ),
            "note": (
                "Расстояние от уреза целевого года до береговой линии опорного года по "
                "всем пикселям уреза области интереса. Это НЕ тренд из полей выше: там "
                "оценена скорость по окну лет, здесь — полная разность двух положений. "
                "Год без альтиметрии допустим: величина геометрическая и ряда уровня не "
                "требует."
            ),
            "not_comparable_with_publications": (
                "ЭТА ВЕЛИЧИНА НЕ СОПОСТАВИМА С ПУБЛИКУЕМЫМ ОТСТУПЛЕНИЕМ БЕРЕГА и не "
                "должна с ним сравниваться. Расстояние считается до ближайшей суши "
                "опорного года, поэтому банка, обнажившаяся посреди широкого бассейна, "
                "даёт десятки километров из-за размера бассейна, а не из-за движения "
                "берега. На прежней, малой области это портило только максимум, и здесь "
                "прежде стояла оговорка «читайте p90, а не максимум». На области, "
                "покрывающей всё побережье, артефакт захватил и p90: он вырос с "
                "10,8-41,6 км до 45-74 км при том же явлении. Сопоставимая с "
                "публикациями величина — смещение ПО УЧАСТКАМ (поля shift_*), где "
                "измерение привязано к берегу и к стране."
            ),
        },
        "datum_free": True,
        "note": (
            "Смещение измерено как изменение медианного расстояния от уреза до опорной "
            "береговой линии. Разность положений не зависит от высотной системы, поэтому "
            "величина не требует пересчёта между шкалой альтиметрии и Балтийской системой. "
            "Сегменты, где интервал шире величины либо смещение вышло за пределы ячейки, "
            "в сводные числа не включены."
        ),
    }

    G.OUT_DIR.mkdir(parents=True, exist_ok=True)
    (G.OUT_DIR / "shift.geojson").write_text(
        json.dumps(
            {"type": "FeatureCollection", "summary": summary, "features": features},
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (G.OUT_DIR / "shift_summary.json").write_text(
        json.dumps(summary, indent=1, ensure_ascii=False), encoding="utf-8"
    )

    print(f"\nсегментов с урезом: {len(features)}")
    print(f"  значимых: {summary['segments_significant']}")
    print(f"  смещение вышло за ячейку (исключены): {summary['segments_exceeding_cell']}")
    print(f"  у края расчётной сетки (исключены):   {summary['segments_at_grid_edge']}")
    print(f"  вне территории Казахстана (исключены): {summary['segments_outside_kazakhstan']}")
    print(f"  опорный год достроен >25% (исключены): {summary['segments_reference_gap']}")
    print(f"  пригодных к публикации: {len(usable)}")
    if shifts.size:
        print(
            f"смещение за {span_years} лет: медиана {summary['shift_median_m']} м, "
            f"p90 {summary['shift_p90_m']} м, максимум {summary['shift_max_m']} м"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
