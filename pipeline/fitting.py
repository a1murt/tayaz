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

# Объявленный уровень доверия интервала отметки. Раньше уровня не было вовсе:
# принимались «все разрезы с ошибкой не более минимума плюс один», и это число
# 1 не следовало ни из чего.
CONFIDENCE = 0.95


def tolerance_from_fit_quality(
    best_err: np.ndarray, n_valid: np.ndarray, confidence: float = CONFIDENCE
) -> np.ndarray:
    """Сколько лишних ошибок принимать сверх минимума, чтобы накрыть отметку.

    ЗАЧЕМ ЭТО НЕ КОНСТАНТА. Прежнее правило `tolerance = best_err + 1` двигало
    порог вместе с ошибкой: пиксель с нулём несогласованных лет и пиксель с
    шестью принимали одинаковую добавку, поэтому ширина полосы не реагировала на
    качество подгонки. Измерено на реальном артефакте: медианная неопределённость
    0,174 м при нулевой ошибке против 0,184 м при шести — то есть величина, всю
    себя посвящённая надёжности, от надёжности почти не зависела.

    ОТКУДА БЕРЁТСЯ ЧИСЛО. Пусть истинный разрез k0, а каждое наблюдение
    независимо ошибочно с вероятностью p. Сдвиг разреза на одну позицию вправо
    перекладывает ровно одно наблюдение на сухую сторону: число ошибок растёт на
    1, если это наблюдение верное (вероятность 1-p), и падает на 1, если оно
    ошибочно (вероятность p). Значит разность `ошибки(k0 + j) - ошибки(k0)` —
    случайное блуждание с шагом ±1 и сносом вверх.

    Отсюда задача сводится к классическому разорению игрока: вероятность когда-
    либо опуститься на m ниже старта равна rho^m, где rho = p/(1-p). Блуждание
    двустороннее (влево и вправо от k0 независимо), поэтому

        P(истинный разрез попал в принятое множество) = (1 - rho^(Δ+1))²

    Отсюда Δ = log(1 - sqrt(доверие)) / log(rho) - 1, округлённое вверх.

    Оценка p берётся по самому пикселю со сглаживанием Джеффриса,
    p = (ошибок + 0.5) / (валидных лет + 1): без сглаживания пиксель с нулём
    ошибок дал бы p = 0 и бесконечно узкую полосу.

    ЧЕГО ЭТОТ ИНТЕРВАЛ НЕ ДЕЛАЕТ. Он предполагает НЕЗАВИСИМЫЕ ошибки с общей для
    пикселя вероятностью. В действительности ошибки коррелированы во времени и в
    пространстве: остаточная облачность, полосы выпадений Landsat-7 в режиме
    SLC-off, сгонно-нагонные события портят целый год сразу. Поэтому фактическое
    покрытие НИЖЕ объявленного, и насколько — по этим данным неизвестно.
    В обратную сторону работает конечность ряда: у края шкалы блуждание обрывается
    раньше, чем успевает уйти вниз, и там интервал консервативен.
    """
    # float32, а не float64: на расширенной области каждый временный массив
    # такого размера стоит 175 МБ против 88, а их здесь три. Точности с избытком —
    # результат всё равно округляется вверх до целого числа наблюдений.
    p = (best_err.astype(np.float32) + np.float32(0.5)) / (
        n_valid.astype(np.float32) + np.float32(1.0)
    )
    # Верхняя граница 0,45: при p >= 0.5 сноса нет, блуждание возвратно и
    # интервал не определён. Такие пиксели всё равно отсеиваются MAX_FIT_ERRORS.
    np.clip(p, 1e-6, 0.45, out=p)

    # Дальше всё считается на месте: каждый новый временный массив такого
    # размера — ещё 88 МБ, а промежуточные значения нигде больше не нужны.
    rho = p / (np.float32(1.0) - p)
    np.log(rho, out=rho)
    delta = np.full_like(rho, np.log(np.float32(1.0 - np.sqrt(confidence))))
    delta /= rho
    delta -= np.float32(1.0)
    np.maximum(delta, 0.0, out=delta)
    return np.ceil(delta).astype(np.int16)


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

    # Второй проход: границы множества разрезов, накрывающих отметку с объявленным
    # уровнем доверия. Добавка к минимуму своя у каждого пикселя и зависит от того,
    # насколько согласованы его наблюдения (см. tolerance_from_fit_quality).
    delta = tolerance_from_fit_quality(best_err, n_valid)
    tolerance = best_err + delta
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

    # Границы полосы берутся по НАБЛЮДЁННЫМ уровням, а не по серединам между ними.
    # При разрезе k пиксель наблюдался сушей на уровне levels_sorted[k-1] и водой
    # на levels_sorted[k], значит отметка лежит между ними ЦЕЛИКОМ, а не в
    # середине. Прежняя редакция строила полосу по серединам и потому занижала её
    # на полшага сетки уровней с каждой стороны, а при единственном принятом
    # разрезе схлопывала в НОЛЬ — заявляя точное знание там, где данные различают
    # лишь соседние годы. Дискретность ряда — самостоятельный источник
    # неопределённости, и он не исчезает от того, что подгонка идеальна.
    #
    # Края шкалы: разрез 0 («вода во все годы») и n_obs («суша во все годы») не
    # ограничены наблюдением снаружи, там остаётся прежняя достроенная граница —
    # но такие пиксели всё равно отбрасываются ниже как always_water/always_dry.
    lower_bound = np.empty(n_obs + 1, np.float64)
    lower_bound[0] = edges[0]
    lower_bound[1:] = levels_sorted

    upper_bound = np.empty(n_obs + 1, np.float64)
    upper_bound[:n_obs] = levels_sorted
    upper_bound[n_obs] = edges[n_obs]

    band_lo = lower_bound[np.clip(near_lo, 0, n_obs)]
    band_hi = upper_bound[np.clip(near_hi, 0, n_obs)]

    # Полуширина СИММЕТРИЧНОГО интервала вокруг точечной оценки, накрывающего всю
    # полосу. Полоса не симметрична относительно оценки (оценка — середина
    # лучшего разреза, а полоса может уходить в одну сторону сильнее), а
    # потребитель читает пару «отметка ± неопределённость» как симметричную.
    # Берём большее плечо: пусть интервал будет шире полосы, чем уже неё.
    uncertainty = np.maximum(drying - band_lo, band_hi - drying).astype(np.float32)

    always_water = best_k == 0
    always_dry = best_k == n_obs
    unreliable = best_err > MAX_FIT_ERRORS
    too_few = n_valid < MIN_VALID_YEARS

    invalid = always_water | always_dry | unreliable | too_few
    drying[invalid] = np.nan
    uncertainty[invalid] = np.nan

    delta[invalid] = 0

    return {
        "drying_level": drying,
        "uncertainty": uncertainty,
        # Добавка к минимуму ошибок сохраняется в артефакте: без неё нельзя
        # проверить, откуда взялась ширина полосы у конкретного пикселя.
        "tolerance_delta": delta.astype(np.uint8),
        "confidence": CONFIDENCE,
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
