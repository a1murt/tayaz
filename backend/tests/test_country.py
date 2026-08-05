"""
Тесты отнесения участка берега к стране.

ЗАЧЕМ ЭТО ВООБЩЕ ЕСТЬ. Область интереса — прямоугольник, и на побережье в нём
приходится не одна страна. Правовая рамка продукта казахстанская: Водный кодекс
РК и Правила № 120-НҚ к берегу Туркменистана не применяются, поэтому сегмент с
такой привязкой был бы ссылкой на норму, которая к нему не относится.

ПОЧЕМУ ТЕСТ ИМЕННО ТАКОЙ. Первая редакция модуля спрашивала «близка ли суша
Казахстана» и отбросила как чужой Северный Култук — участок с максимальным
измеренным отступлением, безусловно казахстанский. Причина: контур LSIB это
СУША, море в него не входит, и урез, ушедший на десятки километров, оказывается
далеко от любой суши. Проверка штрафовала ровно то, ради чего продукт
существует. Поэтому здесь проверяются точки НА УРЕЗЕ, а не только на берегу.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "pipeline"))

STATES = ROOT / "data" / "caspian_states.geojson"
needs_states = pytest.mark.skipif(not STATES.exists(), reason="нет контуров стран")


@needs_states
@pytest.mark.parametrize(
    "name, lon, lat, expected",
    [
        ("Актау, суша", 51.16, 43.65, "Kazakhstan"),
        ("устье Урала", 51.80, 46.80, "Kazakhstan"),
        ("юг Мангистау", 52.60, 42.10, "Kazakhstan"),
        ("Кара-Богаз-Гол", 53.50, 41.35, "Turkmenistan"),
        ("Туркменбаши", 52.96, 40.02, "Turkmenistan"),
    ],
)
def test_known_places_are_attributed_correctly(name, lon, lat, expected) -> None:
    from country import attribute

    nearest, _ = attribute(lon, lat)
    assert nearest[0] == expected, f"{name} отнесён к {nearest[0]}"


@needs_states
def test_retreated_waterline_stays_with_its_country() -> None:
    """Урез, отступивший на десятки километров, обязан остаться казахстанским.

    Это регрессионный тест на конкретную ошибку: проверка «близка ли суша
    Казахстана» отбрасывала Северный Култук, потому что море в контур суши не
    входит и отступивший урез лежит от неё далеко.
    """
    from country import is_kazakhstan

    # Северный Култук и северный Кайдак — участки максимального отступления.
    for lon, lat in ((52.561, 45.472), (52.981, 46.418)):
        kazakh, _ = is_kazakhstan(lon, lat)
        assert kazakh[0], f"урез ({lat}, {lon}) отнесён не к Казахстану"


@needs_states
def test_offshore_border_area_is_marked_as_uncertain() -> None:
    """В море у стыка границ отнесение обязано помечаться неуверенным.

    Морские границы секторов Каспия заданы соглашениями по срединной линии, и в
    открытых наборах их нет. Ближайшая суша — приближение, и там, где вторая
    страна почти так же близка, приписывать участок одной стороне нельзя.

    Точка выбрана не на глаз, а поиском по сетке: (45,90 с.ш., 49,30 в.д.) —
    вода севернее казахстанского берега, где суша России ближе казахстанской
    всего на километр. Дельта Волги для этого теста не годится, хотя и стоит у
    границы: она лежит НА российской суше, и отнести её уверенно правильно.
    """
    from country import attribute

    _, confident = attribute(49.30, 45.90)
    assert not confident[0], "участок в море у стыка границ помечен как уверенный"

    # Глубоко внутри казахстанского берега сомнений быть не должно.
    _, confident = attribute(51.16, 43.65)
    assert confident[0]


@needs_states
def test_land_inside_a_country_is_never_given_to_a_neighbour() -> None:
    """Точка внутри страны принадлежит ей, как бы близко ни шла чужая граница.

    Регрессия на вторую ошибку модуля: отнесение по ближайшей суше меряет
    расстояние до ГРАНИЦЫ, а у точки посреди страны собственная граница далеко.
    Плато Устюрт из-за этого уходило Туркменистану, и такие точки не редкость —
    в области есть внутренние соры, дающие «урез» вдали от моря.
    """
    from country import attribute

    for lon, lat in ((53.76, 43.63), (54.00, 44.20), (52.50, 44.00)):
        nearest, confident = attribute(lon, lat)
        assert nearest[0] == "Kazakhstan", f"({lat}, {lon}) отнесена к {nearest[0]}"
        assert confident[0], f"({lat}, {lon}) помечена неуверенной, хотя лежит на суше"


@needs_states
def test_shift_layer_excludes_foreign_segments_from_headline() -> None:
    """Сводные числа считаются только по казахстанским участкам."""
    import json

    path = ROOT / "data" / "out" / "shift.geojson"
    if not path.exists():
        pytest.skip("слой смещения не собран")

    layer = json.loads(path.read_text(encoding="utf-8"))
    features = layer["features"]
    summary = layer["summary"]

    assert all("in_kazakhstan" in f["properties"] for f in features)
    assert summary["segments_outside_kazakhstan"] == sum(
        1 for f in features if not f["properties"]["in_kazakhstan"]
    )

    # Полное правило отбора проверяется в test_api; здесь важно только одно —
    # что чужой сегмент в сводные числа попасть не может. Дублировать правило
    # во втором тесте значило бы завести вторую копию, которая разойдётся.
    assert summary["segments_usable"] <= summary["segments_significant"] - sum(
        1
        for f in features
        if f["properties"]["significant"] and not f["properties"]["in_kazakhstan"]
    )
