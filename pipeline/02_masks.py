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


def build_mask_image(year: int):
    """Бинарная водная маска года как ee.Image (uint8, 255 = нет данных).

    Порог 0,5 по доле «водных» наблюдений тождественен порогу 0 по медиане
    MNDWI, но не требует держать все значения пикселя в памяти — см.
    gee_common.landsat_water_fraction.
    """
    fraction, observations = G.landsat_water_fraction(year)
    water = fraction.gt(0.5).rename("water")
    # Где ни одного валидного наблюдения — явный код 255: «сухо» и «не знаем»
    # обязаны различаться, иначе регрессия обучится на пропусках.
    return water.updateMask(observations.gt(0)).unmask(255).toUint8()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--years", type=int, nargs="*", default=None)
    parser.add_argument("--force", action="store_true", help="перекачать уже сохранённые годы")
    args = parser.parse_args()

    years = args.years or YEARS
    MASK_DIR.mkdir(parents=True, exist_ok=True)

    G.init_ee()

    for year in years:
        target = MASK_DIR / f"water_{year}.npy"
        if target.exists() and not args.force:
            print(f"{year}: уже есть, пропуск", flush=True)
            continue

        started = time.time()
        scenes = G.landsat_scene_count(year)
        arr = G.fetch_array(build_mask_image(year))
        water = arr["water"] if arr.dtype.names else arr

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
