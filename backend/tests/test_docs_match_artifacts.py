"""
Числа в документации обязаны совпадать с артефактами.

ЗАЧЕМ ЭТО ТЕСТ, А НЕ ДИСЦИПЛИНА. За эту работу расхождение документации с
данными всплывало трижды и каждый раз выглядело одинаково безобидно: четыре
числа из шести в README относились к прежнему прогону; `validation.json` был
собран кодом, которого уже не существовало; слой изогипс отдавался от одной
модели вместе с паспортом другой. Дисциплина «не забывать править README» не
сработала ни разу — потому что забывают не по злому умыслу, а потому, что
пересчёт и правка текста разнесены во времени.

Проверка устроена так, чтобы падать ГРОМКО и указывать, какое именно число
разошлось и где. Она не проверяет весь текст: сверяются заголовочные величины,
то есть те, которые прочитают первыми и на которые сошлются.

Если тест упал после честного пересчёта — правьте документ, а не тест. Верен
артефакт: он посчитан кодом, а текст набран руками.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "out"


def _load(name: str) -> dict:
    path = OUT / name
    if not path.exists():
        pytest.skip(f"нет артефакта {name}")
    return json.loads(path.read_text(encoding="utf-8"))


def _number(text: str, pattern: str) -> float:
    """Достаёт число из документа по образцу, понимая русскую запись."""
    match = re.search(pattern, text)
    if match is None:
        raise AssertionError(f"в документе не найдено место по образцу {pattern!r}")
    raw = match.group(1)
    # Неразрывные и обычные пробелы в разрядах, запятая как дробная часть.
    raw = raw.replace(" ", "").replace(" ", "").replace(",", ".")
    return float(raw)


# Заголовочные величины: где написано, каким образцом достаётся, чему обязано
# равняться и с каким допуском. Допуск нужен там, где в тексте округление.
CHECKS = [
    (
        "README.md",
        r"Медиана смещения за 9 лет — \*\*(\d[\d\s ]*) м\*\*",
        lambda: _load("shift_summary.json")["shift_median_m"],
        1.0,
        "медиана смещения",
    ),
    (
        "README.md",
        r"на \*\*(\d+) участках \(\d+%\)\*\*",
        lambda: _load("shift_summary.json")["segments_significant"],
        0.0,
        "число значимых участков",
    ),
    (
        "README.md",
        r"среднее смещение уреза \*\*([\d,]+) м\*\*",
        lambda: _load("validation.json")["holdout"]["mean_displacement_m"],
        0.05,
        "ошибка на отложенных годах",
    ),
    (
        "README.md",
        r"согласие \*\*([\d,]+)%\*\*",
        lambda: 100 * _load("validation.json")["jrc_cross_check"]["mean_agreement"],
        0.01,
        "согласие с масками JRC",
    ),
    (
        "README.md",
        r"\*\*(\d+)% от наблюдённого\*\*",
        lambda: 100 * _load("validation.json")["hypsometry_check"]["ratio"],
        0.5,
        "кривая площадь-уровень",
    ),
    (
        "README.md",
        r"Спирмен \*\*([\d,]+)\*\*",
        lambda: _load("validation.json")["etopo_comparison"]["spearman"],
        0.0005,
        "корреляция с ETOPO1",
    ),
    (
        "README.md",
        r"Разрешено \*\*([\d\s ]+) пикселей",
        lambda: _load("fit_meta.json")["resolved_pixels"],
        0.0,
        "число разрешённых пикселей",
    ),
    (
        "README.md",
        r"медианная неопределённость отметки \*\*([\d,]+) м\*\*",
        lambda: _load("fit_meta.json")["median_uncertainty_m"],
        0.0005,
        "медианная неопределённость",
    ),
    (
        "docs/JURY.md",
        r"средняя ошибка положения уреза \*\*([\d,]+) м\*\*",
        lambda: _load("validation.json")["holdout"]["mean_displacement_m"],
        0.05,
        "ошибка на отложенных годах (жюри)",
    ),
    (
        "docs/JURY.md",
        r"Медиана смещения за 9 лет — \*\*(\d[\d\s ]*) м\*\*",
        lambda: _load("shift_summary.json")["shift_median_m"],
        1.0,
        "медиана смещения (жюри)",
    ),
]


@pytest.mark.parametrize(
    "document, pattern, expected, tolerance, label",
    CHECKS,
    ids=[check[4] for check in CHECKS],
)
def test_documented_number_matches_artefact(
    document: str, pattern: str, expected, tolerance: float, label: str
) -> None:
    path = ROOT / document
    if not path.exists():
        pytest.skip(f"нет документа {document}")

    written = _number(path.read_text(encoding="utf-8"), pattern)
    actual = float(expected())

    assert abs(written - actual) <= tolerance, (
        f"{label}: в {document} написано {written}, а артефакт даёт {actual}. "
        "Верен артефакт — он посчитан кодом; правьте документ, а не тест."
    )


def test_deck_is_not_older_than_the_artefacts() -> None:
    """Презентация собирается из артефактов и обязана быть не старше их.

    Слайды правят перед защитой, а не при пересчёте модели, поэтому устаревшие
    числа живут на них дольше всего. Проверяется время файла, а не содержимое:
    сборщик читает данные напрямую, и если он новее — числа в нём верны.
    """
    deck = ROOT / "docs" / "TAYAZ.pptx"
    summary = OUT / "shift_summary.json"
    if not deck.exists() or not summary.exists():
        pytest.skip("нет презентации или артефакта")

    assert deck.stat().st_mtime >= summary.stat().st_mtime - 1, (
        "презентация старше артефактов: пересоберите её командой make deck"
    )
