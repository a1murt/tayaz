"""
Тесты интервала отметки осушения (аудит данных, находка D-9).

ЧТО БЫЛО НЕ ТАК. Прежний оценщик принимал «все разрезы с ошибкой не более
минимума плюс один». Порог двигался вместе с ошибкой, поэтому пиксель с нулём
несогласованных лет и пиксель с шестью получали одинаковую добавку: величина,
вся посвящённая надёжности, от надёжности почти не зависела. Измерено на
реальном артефакте: 0,174 м при нулевой ошибке против 0,184 м при шести.
Уровня доверия у интервала не было объявлено вовсе.

Отдельно полоса строилась по СЕРЕДИНАМ между уровнями, а не по наблюдённым
уровням, и при единственном принятом разрезе схлопывалась в ноль — то есть
заявляла точное знание отметки там, где данные различают лишь соседние годы.

ЧТО ПРОВЕРЯЕТСЯ ЗДЕСЬ. Не «функция что-то возвращает», а три свойства, которых
у прежней редакции не было: интервал реагирует на качество подгонки, он не
может обратиться в ноль, и он накрывает истину с объявленной частотой.

Последний тест — калибровочный, и это надо понимать буквально: он проверяет
интервал ПОД ЕГО СОБСТВЕННОЙ МОДЕЛЬЮ независимых ошибок. На реальных данных
ошибки коррелированы (облачность, полосы SLC-off, сгонно-нагонные события
портят целый год сразу), поэтому фактическое покрытие ниже. Тест доказывает
отсутствие ошибки в выводе, а не пригодность модели к натуре.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))

from fitting import CONFIDENCE, fit_drying_level, tolerance_from_fit_quality  # noqa: E402

# Ряд, повторяющий реальный по размаху и числу лет.
LEVELS = np.linspace(-28.015, -25.94, 30)
SPACING = float(LEVELS[1] - LEVELS[0])


def _simulate(p: float, count: int, seed: int) -> tuple[np.ndarray, dict]:
    """Пиксели с известной отметкой и независимыми ошибками с вероятностью p."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(LEVELS[0], LEVELS[-1], size=(1, count))
    truth = LEVELS[:, None, None] > theta[None, :, :]
    observed = np.where(truth ^ (rng.random(truth.shape) < p), 1, 0).astype(np.uint8)
    return theta[0], fit_drying_level(observed, LEVELS)


def test_tolerance_grows_with_the_share_of_inconsistent_years() -> None:
    """Добавка к минимуму обязана расти вместе с долей несогласованных лет.

    Это и есть суть D-9: прежняя добавка была константой 1 и не следовала ни из
    чего. Нынешняя выведена из вероятности разорения случайного блуждания.
    """
    n_valid = np.full(7, 30, np.uint8)
    errors = np.arange(7, dtype=np.int16)
    delta = tolerance_from_fit_quality(errors, n_valid)

    assert delta[0] == 0, "у пикселя без противоречий добавка не нужна"
    assert np.all(np.diff(delta) >= 0), f"добавка немонотонна: {delta}"
    assert delta[6] > delta[0], "добавка не реагирует на качество подгонки"


def test_uncertainty_reacts_to_noise() -> None:
    """Ширина интервала обязана расти с уровнем шума.

    Прежний оценщик давал 0,0716 м при любом шуме — от нулевого до двадцати
    процентов ошибок. Проверяется именно РОСТ, а не конкретные числа: они
    зависят от шага ряда уровня.
    """
    widths = []
    for index, p in enumerate((0.0, 0.05, 0.20)):
        _, fit = _simulate(p, 1500, seed=1000 + index)
        resolved = np.isfinite(fit["drying_level"][0])
        widths.append(float(np.median(fit["uncertainty"][0][resolved])))

    assert widths[0] < widths[1] < widths[2], f"интервал не реагирует на шум: {widths}"
    assert widths[2] / widths[0] > 2, (
        f"реакция слишком слабая ({widths[2] / widths[0]:.2f}x): именно этим был плох "
        "прежний оценщик, дававший 1,06x"
    )


def test_uncertainty_never_collapses_below_the_discretisation_floor() -> None:
    """Даже на идеальных данных интервал не уже половины шага ряда уровня.

    Отметка известна лишь с точностью до промежутка между соседними годами:
    пиксель наблюдался сушей на одном уровне и водой на следующем. Прежняя
    редакция строила полосу по серединам промежутков и на чистых данных давала
    ноль — заявляя знание, которого в наблюдениях нет.
    """
    _, fit = _simulate(0.0, 800, seed=7)
    resolved = np.isfinite(fit["drying_level"][0])
    values = fit["uncertainty"][0][resolved]

    assert values.size > 0
    assert np.all(values > 0), "нулевая неопределённость — заявленное точное знание"
    assert np.all(values >= SPACING / 2 - 1e-6), (
        f"минимум {values.min():.4f} м меньше половины шага ряда {SPACING / 2:.4f} м"
    )


@pytest.mark.parametrize("p", [0.0, 0.02, 0.05, 0.10, 0.20])
def test_interval_covers_the_truth_at_the_declared_rate(p: float) -> None:
    """Калибровка: истинная отметка попадает в интервал с объявленной частотой.

    Допуск снизу — 0,90 при объявленных 0,95. Он не «на всякий случай»: вывод
    добавки опирается на бесконечное блуждание, а ряд конечен, оценка доли
    ошибок берётся по самому пикселю и смещена вниз (минимум по разрезам), и
    оба эффекта тянут покрытие в разные стороны.
    """
    theta, fit = _simulate(p, 3000, seed=int(p * 1000) + 11)
    drying = fit["drying_level"][0]
    uncertainty = fit["uncertainty"][0]
    resolved = np.isfinite(drying)
    assert resolved.sum() > 1000, "слишком мало разрешённых пикселей для оценки покрытия"

    truth = theta[resolved]
    covered = (truth >= drying[resolved] - uncertainty[resolved]) & (
        truth <= drying[resolved] + uncertainty[resolved]
    )
    rate = float(covered.mean())
    assert rate >= 0.90, f"покрытие {rate:.3f} при объявленных {CONFIDENCE}"


def test_point_estimate_is_untouched_by_the_interval_change() -> None:
    """Смена оценщика интервала не должна двигать саму отметку.

    Иначе поменялись бы все четыре проверки модели, и разбирать пришлось бы уже
    не D-9, а расхождение чисел. Точечная оценка берётся из первого прохода и от
    ширины полосы не зависит — тест это фиксирует.
    """
    _, fit = _simulate(0.05, 500, seed=3)
    drying = fit["drying_level"][0]
    resolved = np.isfinite(drying)

    # Отметка обязана лежать строго внутри наблюдённого диапазона уровней
    # и совпадать с одной из середин между соседними уровнями.
    midpoints = (LEVELS[:-1] + LEVELS[1:]) / 2
    values = np.unique(drying[resolved])
    assert np.all(
        np.min(np.abs(values[:, None] - midpoints[None, :]), axis=1) < 1e-4
    ), "точечная оценка перестала быть серединой промежутка между уровнями"
