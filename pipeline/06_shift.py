"""
Шаг 6. Измеренное смещение береговой линии по сегментам побережья.

ЭТО ЯДРО ПРОДУКТА. Всё остальное — обвязка.

ЗАЧЕМ. Правила установления водоохранных зон и полос требуют в составе исходных
данных проекта величину «ширина естественного изменения берегов за десятилетний
период». Проектная организация обязана её предоставить, а взять её негде: на
30 километрах осушенного дна нет ни одной съёмки, а действующая картооснова
издана в 1992-2009 годах. Мы её измеряем по 30 годам спутниковых наблюдений.

ПОЧЕМУ ИМЕННО СМЕЩЕНИЕ, А НЕ ОТМЕТКА. У нас нет способа корректно перевести
шкалу альтиметрии DAHITI в Балтийскую систему высот, в которой закон задаёт
отметку минус 27 метров: ни один нормативный акт не называет систему высот для
этой отметки, а численного соотношения между системами для казахстанского
побережья в открытых источниках не существует. Оценка сдвига по двум парам
значений даёт доверительный интервал около половины метра — больше, чем вся
точность модели.

В РАЗНОСТИ ДВУХ ПОЛОЖЕНИЙ УРЕЗА ДАТУМ СОКРАЩАЕТСЯ ТОЖДЕСТВЕННО. Поэтому
смещение берега измеримо честно, а абсолютная отметка — нет. Продукт продаёт
то, что измеримо.

КАК СЧИТАЕТСЯ. Побережье режется на сегменты регулярной сеткой. Внутри каждого
сегмента для каждого года считается площадь суши, появившейся относительно
первого года окна, и делится на длину береговой линии этого сегмента — это
средняя ширина полосы осушения, то есть смещение уреза в метрах. По ряду
смещений за годы окна строится линейный тренд; десятилетнее смещение — тренд,
умноженный на десять, а доверительный интервал берётся из разброса остатков.

Оценщик «площадь, делённая на длину» — тот же самый, которым проверяется модель
на отложенных годах (04_validate.py), поэтому его свойства уже измерены.

Запуск:  python pipeline/06_shift.py
         python pipeline/06_shift.py --window 10 --segment-km 5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gee_common as G  # noqa: E402
from fitting import shoreline_length_m  # noqa: E402
from provenance import METHOD_VERSION  # noqa: E402

# Каталог масок: по имени области интереса, либо явным путём через
# TAYAZ_MASK_DIR (удобно для прогонов на прежней области).
MASK_DIR = (
    Path(os.environ["TAYAZ_MASK_DIR"])
    if os.getenv("TAYAZ_MASK_DIR")
    else G.RAW_DIR / f"masks_{os.getenv('TAYAZ_AOI_NAME', 'v2')}"
)

# Минимальная длина береговой линии в сегменте, при которой оценка «площадь на
# длину» имеет смысл. Короткие огрызки берега дают дикие значения.
MIN_SHORE_LENGTH_M = 2000.0

# Минимальное число лет с данными в окне, иначе тренд не строится.
MIN_YEARS_IN_WINDOW = 6


def load_levels() -> dict[int, float]:
    import csv

    path = G.ROOT / "data" / "level_annual.csv"
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if not line.startswith("#")]
    return {
        int(r["year"]): float(r["level_m"])
        for r in csv.DictReader(rows)
        if r["used_for_training"] == "1"
    }


def load_masks(years: list[int]) -> dict[int, np.ndarray]:
    masks = {}
    for year in years:
        path = MASK_DIR / f"water_{year}.npy"
        if path.exists():
            masks[year] = np.load(path)
    return masks


def linear_trend(xs: np.ndarray, ys: np.ndarray) -> tuple[float, float]:
    """Наклон линейного тренда и стандартная ошибка наклона."""
    n = len(xs)
    if n < 3:
        return float("nan"), float("nan")
    x_mean, y_mean = xs.mean(), ys.mean()
    sxx = float(((xs - x_mean) ** 2).sum())
    if sxx <= 0:
        return float("nan"), float("nan")
    slope = float(((xs - x_mean) * (ys - y_mean)).sum() / sxx)
    intercept = y_mean - slope * x_mean
    residuals = ys - (slope * xs + intercept)
    # Несмещённая оценка дисперсии остатков при двух подогнанных параметрах.
    residual_var = float((residuals ** 2).sum() / (n - 2)) if n > 2 else float("nan")
    slope_se = math.sqrt(residual_var / sxx) if residual_var >= 0 else float("nan")
    return slope, slope_se


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=10, help="длина окна в годах")
    parser.add_argument("--segment-km", type=float, default=5.0, help="сторона сегмента, км")
    args = parser.parse_args()

    levels = load_levels()
    all_years = sorted(levels)
    window_years = [y for y in all_years if y >= all_years[-1] - args.window + 1]
    masks = load_masks(window_years)
    if len(masks) < MIN_YEARS_IN_WINDOW:
        raise SystemExit(
            f"в окне только {len(masks)} лет с масками, нужно минимум {MIN_YEARS_IN_WINDOW}"
        )

    years = sorted(masks)
    print(f"окно: {years[0]}..{years[-1]}, лет с данными {len(years)}")

    base_year = years[0]
    base = masks[base_year]
    height, width = base.shape

    step = max(1, int(round(args.segment_km * 1000 / G.SCALE_M)))
    print(f"сегмент {args.segment_km} км = {step} пикселей; сетка {height // step} x {width // step}")

    base_water = base == 1
    base_valid = base != 255

    features = []
    box = G.grid_meta(base.shape)["aoi_wgs84"]

    for row0 in range(0, height - step + 1, step):
        for col0 in range(0, width - step + 1, step):
            sl = (slice(row0, row0 + step), slice(col0, col0 + step))

            tile_base_water = base_water[sl] & base_valid[sl]
            shore_m = shoreline_length_m(tile_base_water, G.SCALE_M)
            if shore_m < MIN_SHORE_LENGTH_M:
                continue

            xs, ys = [], []
            for year in years:
                tile = masks[year][sl]
                valid = (tile != 255) & base_valid[sl]
                if valid.mean() < 0.5:
                    continue
                # суша, появившаяся относительно первого года окна
                emerged = tile_base_water & (tile == 0) & valid
                area_m2 = float(emerged.sum()) * G.SCALE_M * G.SCALE_M
                xs.append(year)
                ys.append(area_m2 / shore_m)

            if len(xs) < MIN_YEARS_IN_WINDOW:
                continue

            xs_a, ys_a = np.array(xs, float), np.array(ys, float)
            slope, slope_se = linear_trend(xs_a, ys_a)
            if not math.isfinite(slope):
                continue

            decade = slope * 10.0
            # 95% интервал по t-приближению 1.96 — при 8-10 точках это чуть
            # оптимистично, поэтому интервал сопровождается числом лет.
            decade_ci = 1.96 * slope_se * 10.0 if math.isfinite(slope_se) else float("nan")

            centre_row = row0 + step / 2
            centre_col = col0 + step / 2
            lon = box["lon_min"] + (centre_col / width) * (box["lon_max"] - box["lon_min"])
            lat = box["lat_max"] - (centre_row / height) * (box["lat_max"] - box["lat_min"])

            features.append(
                {
                    "type": "Feature",
                    "geometry": {"type": "Point", "coordinates": [round(lon, 5), round(lat, 5)]},
                    "properties": {
                        "shift_10y_m": round(decade, 1),
                        "shift_ci95_m": round(decade_ci, 1) if math.isfinite(decade_ci) else None,
                        "rate_m_per_year": round(slope, 2),
                        "observed_total_m": round(float(ys_a[-1]), 1),
                        "years": len(xs),
                        "year_from": int(xs[0]),
                        "year_to": int(xs[-1]),
                        "shore_length_km": round(shore_m / 1000, 2),
                        # Признак, по которому потребитель обязан отличать
                        # измеренное от неразличимого: если интервал шире самой
                        # величины, сегмент не даёт значимого ответа.
                        "significant": bool(
                            math.isfinite(decade_ci) and abs(decade) > decade_ci
                        ),
                    },
                }
            )

    significant = [f for f in features if f["properties"]["significant"]]
    shifts = np.array([f["properties"]["shift_10y_m"] for f in significant]) if significant else np.array([])

    summary = {
        "method_version": METHOD_VERSION,
        "window_years": [years[0], years[-1]],
        "segment_km": args.segment_km,
        "segments_total": len(features),
        "segments_significant": len(significant),
        "shift_10y_median_m": round(float(np.median(shifts)), 1) if shifts.size else None,
        "shift_10y_p90_m": round(float(np.percentile(shifts, 90)), 1) if shifts.size else None,
        "shift_10y_max_m": round(float(shifts.max()), 1) if shifts.size else None,
        "datum_free": True,
        "note": (
            "Смещение уреза измерено как разность положений береговой линии между "
            "годами. Разность не зависит от высотной системы, поэтому величина не "
            "требует пересчёта между шкалой альтиметрии и Балтийской системой высот. "
            "Отвечает требованию исходных данных о ширине естественного изменения "
            "берегов за десятилетний период."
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

    print(f"\nсегментов с берегом: {len(features)}")
    print(f"из них значимых (|смещение| > доверительного интервала): {len(significant)}")
    if shifts.size:
        print(f"смещение за десятилетие: медиана {summary['shift_10y_median_m']} м, "
              f"p90 {summary['shift_10y_p90_m']} м, максимум {summary['shift_10y_max_m']} м")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
