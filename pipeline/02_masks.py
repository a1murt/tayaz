"""
Шаг 2. Годовые водные маски 1992-2026 по Landsat.

Для каждого года строится медианный летний композит MNDWI и бинаризуется
порогом 0. Результат — uint8-растр на сетке 120 м:

    0   — суша
    1   — вода
    255 — нет валидных наблюдений (сплошная облачность за всё лето)

Маски складываются в data/raw/masks/ и НЕ попадают в репозиторий (см. .gitignore):
это промежуточные данные объёмом ~130 МБ. В репозиторий идёт только результат
подгонки из шага 3.

Запуск:  python pipeline/02_masks.py
         python pipeline/02_masks.py --years 2015 2016   # выборочно
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gee_common as G  # noqa: E402

# 1992 — первый год альтиметрии DAHITI, раньше нет ряда уровня.
# 2026 — текущий год; летнее окно неполное, но сцен достаточно.
YEARS = list(range(1992, 2027))

# Маски раскладываются по подкаталогу области интереса: смена AOI не должна
# молча смешивать растры разной геометрии в одной папке.
# Каталог масок: по имени области интереса, либо явным путём через
# TAYAZ_MASK_DIR (удобно для прогонов на прежней области).
MASK_DIR = (
    Path(os.environ["TAYAZ_MASK_DIR"])
    if os.getenv("TAYAZ_MASK_DIR")
    else G.RAW_DIR / f"masks_{os.getenv('TAYAZ_AOI_NAME', 'v2')}"
)


# На сколько частей резать летнее окно. Одна часть — прежнее поведение; больше
# частей — меньше сцен в запросе и меньше памяти у Earth Engine. Результат от
# числа частей не зависит (см. gee_common.landsat_water_sum_count).
CHUNKS = int(os.getenv("TAYAZ_CHUNKS", "4"))

# Высота полосы при скачивании, пикселей. Ноль — качать целиком (прежнее
# поведение). На расширенной области цельный запрос даёт 43,8 МБ при лимите
# ответа 48 МБ, то есть работает без запаса.
TILE_ROWS = int(os.getenv("TAYAZ_TILE_ROWS", "0"))


def build_year_mask(year: int) -> tuple[np.ndarray, list[int]]:
    """Годовая маска, собранная из частей летнего окна.

    Возвращает маску uint8 (0 — суша, 1 — вода, 255 — нет наблюдений) и список
    частей окна, реально давших вклад. Второе значение нужно, чтобы неполный год
    можно было отличить от полного: по самой маске это невозможно.
    """
    total_sum = None
    total_count = None
    contributed = []
    for chunk in range(CHUNKS):
        image = G.landsat_water_sum_count(year, chunk, CHUNKS)
        if image is None:
            # Пропуск части — это ПОТЕРЯ НАБЛЮДЕНИЙ, а не безобидная мелочь.
            # Прежняя редакция молча выполняла continue с комментарием «в этой
            # части окна сцен нет» — предположением, которое ничем не
            # проверялось. Доля воды считается по тем сценам, что доехали, и
            # недостача не видна ни в маске, ни в сводке.
            print(f"    часть {chunk + 1}/{CHUNKS}: ПУСТО, наблюдения потеряны", flush=True)
            continue
        contributed.append(chunk + 1)
        # Нарезка на полосы: ответ getDownloadURL ограничен 48 МБ, и на
        # расширенной области цельный запрос упирается в лимит.
        arr = (
            G.fetch_array_tiled(image, rows_per_tile=TILE_ROWS)
            if TILE_ROWS
            else G.fetch_array(image)
        )
        print(f"    часть {chunk + 1}/{CHUNKS}: получена", flush=True)
        part_sum = arr["water_sum"].astype(np.uint32)
        part_count = arr["count"].astype(np.uint32)
        if part_count.max() >= 255:
            raise RuntimeError(
                f"{year}: счётчик наблюдений упёрся в 255 на части {chunk + 1}/{CHUNKS}. "
                "Увеличьте TAYAZ_CHUNKS — иначе доля воды считается по усечённому числу сцен."
            )
        if total_sum is None:
            total_sum, total_count = part_sum, part_count
        else:
            total_sum += part_sum
            total_count += part_count

    if total_count is None:
        raise RuntimeError(f"{year}: ни в одной части летнего окна нет сцен")
    if len(contributed) < CHUNKS:
        # Не отказ, а запись в сводку. Пустая часть окна бывает законной: в
        # ранние годы над областью работал один Landsat-5, и за семнадцать дней
        # сцен могло не быть вовсе. Отказ здесь заблокировал бы годы, у которых
        # данные просто редки. Но и молчать нельзя — доля воды тогда посчитана
        # по неполному набору, а маска выглядит такой же целой, как остальные.
        print(
            f"  ВНИМАНИЕ: вклад дали части {contributed} из {CHUNKS} — "
            "доля воды посчитана по неполному набору сцен",
            flush=True,
        )

    observed = total_count > 0
    # Доля «водных» наблюдений выше половины — тот же порог, что медиана MNDWI
    # по нулю, но собранный из частей.
    water = np.where(observed, (2 * total_sum > total_count).astype(np.uint8), 255)
    return water.astype(np.uint8), contributed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="*", default=None)
    parser.add_argument("--force", action="store_true", help="перекачать уже сохранённые годы")
    args = parser.parse_args()

    years = args.years or YEARS
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    print(
        f"настройки: область {G.AOI_BOUNDS}, частей окна {CHUNKS}, "
        f"полоса {TILE_ROWS or 'без нарезки'}, каталог {MASK_DIR.name}",
        flush=True,
    )
    G.init_ee()

    for year in years:
        target = MASK_DIR / f"water_{year}.npy"
        if target.exists() and not args.force:
            print(f"{year}: уже есть, пропуск", flush=True)
            continue

        started = time.time()
        scenes = G.landsat_scene_count(year)
        water, contributed = build_year_mask(year)

        # Пишем через временный файл и переименовываем: при обрыве посреди записи
        # не остаётся усечённого .npy, который потом молча испортит стек.
        # np.save дописывает расширение .npy, если имя им не заканчивается,
        # поэтому пишем через файловый объект — иначе временный файл создаётся
        # под другим именем и переименование падает.
        tmp = target.with_suffix(".part")
        with tmp.open("wb") as handle:
            np.save(handle, water)
        tmp.replace(target)

        valid = water != 255
        stats = {
            "year": year,
            "scenes": scenes,
            "shape": list(water.shape),
            "valid_fraction": round(float(valid.mean()), 4),
            "water_fraction_of_valid": round(float((water[valid] == 1).mean()), 4),
            "seconds": round(time.time() - started, 1),
            # Состав частей окна пишется в сводку года: без него неполный год
            # неотличим от полного ни по маске, ни по числам.
            "chunks_total": CHUNKS,
            "chunks_contributed": contributed,
        }
        # Сводка по каждому году — отдельным файлом рядом с растром. Общий index.json
        # был бы точкой гонки: экспорт запускается несколькими воркерами
        # параллельно, и они затирали бы записи друг друга.
        target.with_suffix(".json").write_text(
            json.dumps(stats, ensure_ascii=False), encoding="utf-8"
        )

        print(
            f"{year}: сцен={scenes:3d} валидных={stats['valid_fraction']*100:5.1f}% "
            f"вода={stats['water_fraction_of_valid']*100:5.1f}% ({stats['seconds']}с)",
            flush=True,
        )

    done = len(list(MASK_DIR.glob("water_*.npy")))
    print(f"\nготово: {done} лет в {MASK_DIR}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
