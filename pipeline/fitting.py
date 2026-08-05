"""
Алгоритм подгонки TAYAZ, вынесенный отдельно, чтобы его могли использовать и
шаг обучения (03_fit.py), и шаг проверки (04_validate.py), который переобучает
модель без отложенных лет.

Подробное описание метода — в docstring шага 03 и в docs/ARCHITECTURE.md.
"""

from __future__ import annotations

import numpy as np

# Порог допустимой немонотонности: пиксель, у которого даже лучшая ступень
# оставляет больше этого числа несогласованных лет, считается ненадёжным
# (солончаки, временные разливы, остаточная облачность).
MAX_FIT_ERRORS = 6

# Минимум валидных лет, при котором подгонка вообще имеет смысл.
MIN_VALID_YEARS = 10


def fit_drying_level(stack: np.ndarray, levels: np.ndarray) -> dict[str, np.ndarray]:
    """Монотонная ступень «вода / суша» по уровню моря, векторизованно.

    stack  — (n, H, W) uint8: 0 = суша, 1 = вода, 255 = нет данных
    levels — (n,) среднегодовой уровень моря соответствующего года

    Возвращает отметку осушения по каждому пикселю и её неопределённость.
    """
    # Порядок по возрастанию уровня применяется ИНДЕКСОМ, а не пересборкой стека:
    # stack[order] создаёт полную копию (283 МБ на расширенной сетке), тогда как
    # алгоритм всё равно обращается к годам по одному.
    order = np.argsort(levels)
    levels_sorted = levels[order]

    n_obs, height, width = stack.shape
    if n_obs < 3:
        raise ValueError("нужно минимум три года наблюдений")

    # Булевы срезы «вода» и «суша» берутся по одному году за раз и не
    # материализуются целиком. На сетке 2750x2960 полный булев стек за 35 лет —
    # это 283 МБ, а их нужно было два; при расширении области интереса это
    # утраивало пиковую память без всякой нужды: алгоритму на каждом шаге
    # достаточно одного среза.
    n_valid = np.zeros((height, width), np.uint8)
    errors = np.zeros((height, width), np.int16)
    for k in range(n_obs):
        year = stack[order[k]]
        dry_k = year == 0
        # ошибки(0): все наблюдения отнесены к воде, ошибочны все наблюдения «суша»
        errors += dry_k
        n_valid += dry_k | (year == 1)

    initial_errors = errors.copy()
    best_err = errors.copy()
    best_k = np.zeros((height, width), np.int16)

    for k in range(1, n_obs + 1):
        # переносим k-е наблюдение (индекс k-1) на «сухую» сторону разреза
        year = stack[order[k - 1]]
        errors += (year == 1)
        errors -= (year == 0)
        improved = errors < best_err
        np.copyto(best_err, errors, where=improved)
        np.copyto(best_k, np.int16(k), where=improved)

    # Второй проход: границы множества почти оптимальных разрезов (ошибка <= min+1).
    tolerance = best_err + 1
    errors = initial_errors
    near_lo = np.where(errors <= tolerance, np.int16(0), np.int16(n_obs + 1))
    near_hi = np.where(errors <= tolerance, np.int16(0), np.int16(-1))
    for k in range(1, n_obs + 1):
        year = stack[order[k - 1]]
        errors += (year == 1)
        errors -= (year == 0)
        good = errors <= tolerance
        np.copyto(near_lo, np.int16(k), where=good & (np.int16(k) < near_lo))
        np.copyto(near_hi, np.int16(k), where=good & (np.int16(k) > near_hi))

    # Разрез k: k самых низких уровней — суша, остальные — вода. Отметка осушения
    # лежит между levels_sorted[k-1] и levels_sorted[k]; берём середину.
    edges = np.empty(n_obs + 1, np.float64)
    edges[0] = levels_sorted[0] - (levels_sorted[1] - levels_sorted[0]) / 2
    edges[n_obs] = levels_sorted[-1] + (levels_sorted[-1] - levels_sorted[-2]) / 2
    edges[1:n_obs] = (levels_sorted[:-1] + levels_sorted[1:]) / 2

    drying = edges[np.clip(best_k, 0, n_obs)].astype(np.float32)
    band_lo = edges[np.clip(near_lo, 0, n_obs)]
    band_hi = edges[np.clip(near_hi, 0, n_obs)]
    uncertainty = ((band_hi - band_lo) / 2).astype(np.float32)

    always_water = best_k == 0
    always_dry = best_k == n_obs
    unreliable = best_err > MAX_FIT_ERRORS
    too_few = n_valid < MIN_VALID_YEARS

    invalid = always_water | always_dry | unreliable | too_few
    drying[invalid] = np.nan
    uncertainty[invalid] = np.nan

    return {
        "drying_level": drying,
        "uncertainty": uncertainty,
        "fit_errors": best_err.astype(np.uint8),
        "n_valid": n_valid,
        "always_water": always_water,
        "always_dry": always_dry,
        "unreliable": unreliable,
        "levels_sorted": levels_sorted,
    }


def water_at(drying: np.ndarray, always_water: np.ndarray, level: float) -> np.ndarray:
    """Предсказанная маска воды при заданном уровне."""
    resolved = np.isfinite(drying)
    water = np.zeros(drying.shape, dtype=bool)
    water[resolved] = drying[resolved] < level
    return water | always_water


def shoreline_length_m(water: np.ndarray, scale_m: float) -> float:
    """Длина береговой линии как число граничных переходов, умноженное на шаг сетки."""
    horizontal = np.count_nonzero(water[:, 1:] != water[:, :-1])
    vertical = np.count_nonzero(water[1:, :] != water[:-1, :])
    return (horizontal + vertical) * scale_m


def shoreline_displacement_m(
    predicted: np.ndarray, observed: np.ndarray, valid: np.ndarray, scale_m: float
) -> float:
    """Средний сдвиг уреза в метрах.

    Площадь симметрической разности двух масок, делённая на длину береговой
    линии, — это средняя ширина полосы расхождения, то есть среднее смещение
    уреза. Метрика в метрах, а не в процентах пикселей: её можно сопоставить
    с реальным отступлением берега.
    """
    disagreement = np.count_nonzero((predicted != observed) & valid)
    area = disagreement * scale_m * scale_m
    length = shoreline_length_m(observed & valid, scale_m)
    if length <= 0:
        return float("nan")
    return area / length
