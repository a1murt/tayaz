"""
Шаг 1. Ряд уровня Каспийского моря по спутниковой альтиметрии.

Источник: DAHITI (Database for Hydrological Time Series of Inland Waters,
Deutsches Geodätisches Forschungsinstitut, TU München), ряд по Каспийскому морю,
опубликованный в открытом репозитории open-data-kazakhstan/caspian-sea-area-
visualization с обязательной атрибуцией DAHITI.

    Schwatke, C., Dettmering, D., Bosch, W., Seitz, F. (2015): DAHITI - an
    innovative approach for estimating water level time series over inland
    waters using multi-mission satellite altimetry. Hydrol. Earth Syst. Sci.,
    19, 4345-4364. doi:10.5194/hess-19-4345-2015

Покрытие: 1992-09-28 .. 2023-07-22, 1111 измерений с оценкой погрешности.

ВАЖНО ПРО ДАТУМ. Значения DAHITI и значения, которые публикуют казахстанские
ведомства в Балтийской системе высот, НЕ СОВПАДАЮТ: DAHITI даёт -28,33 м в
среднем за 2023 год, тогда как правительство РК называет -29,21 м на 2025 год.
Разница больше, чем даёт наблюдаемая скорость падения, то есть между системами
есть постоянное смещение порядка 0,4-0,5 м.

Поэтому модель TAYAZ целиком работает в шкале DAHITI (внутренне согласованной),
а сценарии падения задаются НЕ абсолютными отметками, а ПРИРАЩЕНИЕМ от последнего
наблюдённого года. Приращение от датума не зависит, и это снимает вопрос о
пересчёте систем высот. См. docs/DECISIONS.md, решение D-02.
"""

from __future__ import annotations

import csv
import io
import statistics
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gee_common as G  # noqa: E402

SOURCE_URL = (
    "https://raw.githubusercontent.com/open-data-kazakhstan/"
    "caspian-sea-area-visualization/main/data/caspian.csv"
)

# Годовое среднее считаем только по годам с достаточным числом проходов
# альтиметра. У 1992 года всего 10 измерений и все за сентябрь-декабрь —
# такое «среднее» смещено сезонным ходом и в обучение не идёт.
# В летнем окне (1 июня - 15 сентября) проходов альтиметра примерно втрое
# меньше, чем за год, поэтому порог соответственно ниже.
MIN_OBS_PER_YEAR = 7

# Ниже этого числа пригодных лет разбор считается неисправностью источника, а не
# коротким рядом. См. проверку в main() — она стоит ДО перезаписи выходного файла.
MIN_USABLE_YEARS = 20

RAW_CSV = G.RAW_DIR / "caspian_level_dahiti.csv"
OUT_CSV = G.ROOT / "data" / "level_annual.csv"


def download() -> str:
    G.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if RAW_CSV.exists():
        print(f"используем локальную копию {RAW_CSV.name}")
        return RAW_CSV.read_text(encoding="utf-8")

    print(f"скачиваем {SOURCE_URL}")
    text = urllib.request.urlopen(SOURCE_URL, timeout=120).read().decode("utf-8")
    RAW_CSV.write_text(text, encoding="utf-8")
    return text


def _in_summer_window(month: int, day: int) -> bool:
    """Совпадает ли дата с окном, по которому строится годовая маска."""
    start_month, start_day = 6, 1  # SUMMER_START_DOY = 152
    end_month, end_day = 9, 15  # SUMMER_END_DOY = 258
    if month < start_month or month > end_month:
        return False
    if month == start_month and day < start_day:
        return False
    if month == end_month and day > end_day:
        return False
    return True


def main() -> int:
    text = download()
    rows = list(csv.DictReader(io.StringIO(text)))

    # Уровень присваивается по ЛЕТНЕМУ окну, а не по календарному году.
    #
    # Маска года строится из сцен за 1 июня - 15 сентября, поэтому сопоставлять
    # её со среднегодовым уровнем неверно: у Каспия выражен сезонный ход, и
    # летний уровень систематически ВЫШЕ среднегодового. По ряду DAHITI
    # 1993-2023 смещение составляет +0,162 м в среднем (размах +0,096..+0,226),
    # что на медианном уклоне 1:889 даёт 144 метра горизонтальной ошибки —
    # больше, чем вся заявленная точность модели. Это была систематическая
    # ошибка, а не шум: она смещала ВСЕ восстановленные отметки в одну сторону.
    by_year: dict[int, list[float]] = defaultdict(list)
    annual: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        year = int(row["date"][:4])
        month = int(row["date"][5:7])
        day = int(row["date"][8:10])
        level = float(row["water level"])
        annual[year].append(level)
        if _in_summer_window(month, day):
            by_year[year].append(level)

    # ПРОВЕРКА ДО ЗАПИСИ, А НЕ ПОСЛЕ. Ряд уровня — вход всей модели: по нему
    # каждой маске присваивается отметка. Усечённый или подменённый источник
    # читается без ошибки, даёт пустой разбор, и прежняя редакция успевала
    # ЗАТЕРЕТЬ рабочий level_annual.csv заголовком без строк, а падала только
    # ниже, на min() по пустому словарю. Порог отделяет неисправность источника
    # от бедных данных: ряд DAHITI покрывает 1992-2023, подгонка обучается на
    # тридцати годах, поэтому меньше двадцати пригодных лет — это отказ выдачи,
    # а не короткий ряд.
    usable = sorted(year for year, values in by_year.items() if len(values) >= MIN_OBS_PER_YEAR)
    if len(usable) < MIN_USABLE_YEARS:
        raise SystemExit(
            f"источник дал {len(rows)} измерений и {len(usable)} пригодных лет "
            f"(порог {MIN_USABLE_YEARS}). Файл {OUT_CSV.name} НЕ перезаписан.\n"
            f"Проверьте {RAW_CSV}: возможно, локальная копия усечена — удалите её "
            "и запустите шаг снова, чтобы скачать ряд заново."
        )
    print(
        f"источник: {len(rows)} измерений, пригодных лет {len(usable)} "
        f"({usable[0]}..{usable[-1]})"
    )

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8", newline="") as handle:
        handle.write(
            "# Среднегодовой уровень Каспийского моря по спутниковой альтиметрии\n"
            "# Источник: DAHITI (DGFI-TUM), Schwatke et al. 2015, doi:10.5194/hess-19-4345-2015\n"
            f"# Получено: {SOURCE_URL}\n"
            f"# Всего измерений: {len(rows)}; годы с числом проходов < {MIN_OBS_PER_YEAR} исключены\n"
            "# Датум: шкала DAHITI, НЕ Балтийская система высот (см. 01_level.py)\n"
        )
        writer = csv.writer(handle)
        writer.writerow(
            ["year", "level_m", "n_obs", "std_m", "annual_mean_m", "summer_minus_annual_m",
             "used_for_training"]
        )

        kept = 0
        for year in sorted(by_year):
            values = by_year[year]
            used = len(values) >= MIN_OBS_PER_YEAR
            kept += int(used)
            summer_mean = statistics.mean(values)
            annual_values = annual.get(year, [])
            annual_mean = statistics.mean(annual_values) if annual_values else None
            writer.writerow(
                [
                    year,
                    f"{summer_mean:.3f}",
                    len(values),
                    f"{statistics.pstdev(values):.3f}" if len(values) > 1 else "0.000",
                    f"{annual_mean:.3f}" if annual_mean is not None else "",
                    f"{summer_mean - annual_mean:+.3f}" if annual_mean is not None else "",
                    int(used),
                ]
            )

    levels = {y: statistics.mean(v) for y, v in by_year.items() if len(v) >= MIN_OBS_PER_YEAR}
    lo, hi = min(levels.values()), max(levels.values())
    first, last = min(levels), max(levels)

    print(f"записано {OUT_CSV}")
    print(f"годов для обучения: {kept} ({first}..{last})")
    print(f"диапазон уровня: {lo:.3f} .. {hi:.3f} м (размах {hi - lo:.2f} м)")
    print(f"уровень {last} года: {levels[last]:.3f} м")
    print(
        "\nВНИМАНИЕ: модель разрешает отметки осушения только внутри наблюдённого\n"
        f"диапазона уровня ({lo:.2f}..{hi:.2f} м). Всё, что ниже {lo:.2f} м, —\n"
        "экстраполяция, и в интерфейсе она должна быть помечена как таковая."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
