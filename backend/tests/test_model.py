"""
Тесты доменной логики. Проверяется не «код не падает», а свойства метода,
которые обязаны выполняться, иначе результат бессмыслен.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))

from fitting import (  # noqa: E402
    fit_drying_level,
    shoreline_displacement_m,
    shoreline_length_m,
    water_at,
)


def make_synthetic(n_years: int = 20, size: int = 12):
    """Искусственный полигон с ИЗВЕСТНОЙ глубиной — эталон для проверки.

    Дно линейно понижается слева направо. Уровень моря падает год за годом.
    Пиксель — вода, если уровень выше его отметки.
    """
    levels = np.linspace(-26.0, -28.0, n_years)
    true_depth = np.linspace(-26.2, -27.8, size)
    depth_grid = np.tile(true_depth, (size, 1))

    stack = np.zeros((n_years, size, size), np.uint8)
    for i, level in enumerate(levels):
        stack[i] = (depth_grid < level).astype(np.uint8)
    return stack, levels, depth_grid


def test_recovers_known_depth_within_level_spacing():
    """Восстановленная отметка не должна отличаться от истинной больше, чем
    на шаг между соседними уровнями: точнее данные в принципе не позволяют."""
    stack, levels, truth = make_synthetic()
    result = fit_drying_level(stack, levels)

    recovered = result["drying_level"]
    resolved = np.isfinite(recovered)
    assert resolved.sum() > 0, "модель не разрешила ни одного пикселя"

    spacing = float(np.abs(np.diff(np.sort(levels))).max())
    error = np.abs(recovered[resolved] - truth[resolved])
    assert error.max() <= spacing, f"ошибка {error.max():.3f} м больше шага уровня {spacing:.3f} м"


def test_monotonicity_water_only_grows_with_level():
    """Свойство метода: чем выше уровень, тем больше воды. Если оно нарушено,
    физический смысл потерян."""
    stack, levels, _ = make_synthetic()
    result = fit_drying_level(stack, levels)

    areas = [
        water_at(result["drying_level"], result["always_water"], level).sum()
        for level in np.sort(levels)
    ]
    assert all(a <= b for a, b in zip(areas, areas[1:])), "площадь воды не монотонна по уровню"


def test_always_water_pixels_are_flagged_not_guessed():
    """Пиксель, бывший водой во все годы, обязан помечаться как неразрешённый,
    а не получать выдуманную отметку на краю шкалы."""
    n_years = 15
    levels = np.linspace(-26.0, -27.5, n_years)
    stack = np.ones((n_years, 4, 4), np.uint8)  # везде и всегда вода

    result = fit_drying_level(stack, levels)
    assert result["always_water"].all()
    assert np.isnan(result["drying_level"]).all(), "выдуманы отметки там, где данных нет"


def test_missing_observations_do_not_break_fit():
    """Годы с пропусками (облачность, SLC-off) не должны ломать подгонку."""
    stack, levels, truth = make_synthetic()
    stack[3] = 255  # целый год выпал
    stack[7, :, :3] = 255  # частичный пропуск

    result = fit_drying_level(stack, levels)
    resolved = np.isfinite(result["drying_level"])
    assert resolved.sum() > 0
    assert result["n_valid"].max() <= len(levels)


def test_uncertainty_is_reported_where_resolved():
    stack, levels, _ = make_synthetic()
    result = fit_drying_level(stack, levels)
    resolved = np.isfinite(result["drying_level"])
    assert np.isfinite(result["uncertainty"][resolved]).all(), "нет оценки неопределённости"
    assert (result["uncertainty"][resolved] >= 0).all()


def test_shoreline_displacement_zero_for_identical_masks():
    mask = np.zeros((10, 10), bool)
    mask[:, :5] = True
    valid = np.ones_like(mask)
    assert shoreline_displacement_m(mask, mask, valid, 120) == 0.0


def test_shoreline_displacement_scales_with_pixel_size():
    """Смещение выражено в метрах: сдвиг уреза на один пиксель должен давать
    величину порядка размера пикселя."""
    observed = np.zeros((20, 20), bool)
    observed[:, :10] = True
    predicted = np.zeros((20, 20), bool)
    predicted[:, :11] = True  # урез сдвинут на один пиксель
    valid = np.ones_like(observed)

    displacement = shoreline_displacement_m(predicted, observed, valid, 120)
    assert 60 <= displacement <= 240, f"неожиданное смещение {displacement}"


def test_shoreline_length_counts_transitions():
    mask = np.zeros((5, 5), bool)
    mask[:, :2] = True
    assert shoreline_length_m(mask, 100) == 5 * 100


def test_fit_rejects_too_short_series():
    with pytest.raises(ValueError):
        fit_drying_level(np.zeros((2, 3, 3), np.uint8), np.array([-26.0, -27.0]))
