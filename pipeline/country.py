"""
Отнесение участка берега к стране по ближайшей суше.

ЗАЧЕМ. Область интереса — прямоугольник, а побережье в нём принадлежит не одной
стране. При расширении области на всё казахстанское побережье в кадр неизбежно
попал чужой берег: туркменский на юге и залив Кара-Богаз-Гол. Публиковать по ним
измерения нельзя — не потому, что числа хуже, а потому, что вся правовая рамка
продукта казахстанская: Водный кодекс РК и Правила № 120-НҚ к берегу
Туркменистана отношения не имеют, и сегмент с такой привязкой был бы ссылкой на
норму, которая к нему не применяется.

ПРАВИЛО СОСТАВНОЕ, И ОБЕ ЕГО ПОЛОВИНЫ ПОЯВИЛИСЬ ИЗ ОШИБОК.

Первая редакция спрашивала, близко ли суша Казахстана. Контур LSIB — это суша
по состоянию на 2017 год, море в него не входит, поэтому урез, отступивший на
десятки километров, лежит внутри того, что контур считает морем, и расстояние
до суши у него велико. Проверка штрафовала ровно те участки, ради которых
продукт существует: Северный Култук с максимальным измеренным отступлением был
отброшен как чужой, и вместе с ним 79 других законных сегментов.

Вторая редакция брала просто ближайшую сушу — и уводила соседу точки ВНУТРИ
Казахстана. Расстояние меряется до ГРАНИЦЫ, а у точки посреди страны
собственная граница далеко, тогда как чужая может оказаться ближе. Поймано на
плато Устюрт (43,63 с.ш., 53,76 в.д.). Случай не редкий: в области есть
внутренние соры и озёра, дающие «урез» вдали от моря.

Действующее правило сначала проверяет принадлежность контуру, и только для
точек вне всякой суши — а урез в море именно таков — берёт ближайшую страну.

ПОЧЕМУ БЕЗ ГЕОМЕТРИЧЕСКИХ БИБЛИОТЕК. Нужны расстояние до контура и сравнение
между странами. Тянуть ради этого shapely с геосом в зависимости пайплайна —
обмен плохой: пятнадцать мегабайт бинарников против сорока строк, которые
проверяются глазами.

ЧЕГО ЭТОТ МОДУЛЬ НЕ ДЕЛАЕТ. Он не определяет морские границы секторов Каспия:
они заданы соглашениями по срединной линии, и в открытых наборах их нет.
Ближайшая суша — приближение, и у стыка границ оно ненадёжно; такие участки
помечаются отдельно, а не приписываются одной из сторон.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
STATES_PATH = ROOT / "data" / "caspian_states.geojson"

KAZAKHSTAN = "Kazakhstan"

# Насколько ближайшая страна должна опережать вторую, чтобы отнесение считалось
# уверенным, в градусах. 0,05 — примерно сторона сегмента (5 км): если разница
# меньше, участок стоит у стыка границ, и приписывать его одной стороне нельзя.
AMBIGUOUS_MARGIN_DEG = 0.05


def _rings(geometry: dict) -> list[np.ndarray]:
    """Все замкнутые контуры геометрии, в каком бы виде она ни пришла."""
    kind = geometry.get("type")

    if kind == "GeometryCollection":
        rings: list[np.ndarray] = []
        for sub in geometry.get("geometries", []):
            rings.extend(_rings(sub))
        return rings
    if kind == "Polygon":
        return [np.asarray(ring, dtype=np.float64) for ring in geometry["coordinates"]]
    if kind == "MultiPolygon":
        return [
            np.asarray(ring, dtype=np.float64)
            for polygon in geometry["coordinates"]
            for ring in polygon
        ]
    # Линии и точки контуром не являются: у пересечения полигона с прямоугольником
    # попадаются вырожденные части, и считать их границей было бы неверно.
    return []


@lru_cache(maxsize=1)
def _states() -> tuple[tuple[str, np.ndarray], ...]:
    """Страна -> её вершины контура одним массивом.

    Контуры объединяются в одну россыпь точек на страну: нужен минимум
    расстояния по стране, а не различение отдельных островов.
    """
    if not STATES_PATH.exists():
        raise FileNotFoundError(
            f"нет контуров {STATES_PATH}. Они выгружаются один раз из "
            "USDOS/LSIB_SIMPLE/2017 и лежат в репозитории"
        )
    document = json.loads(STATES_PATH.read_text(encoding="utf-8"))

    result = []
    for feature in document["features"]:
        rings = _rings(feature["geometry"])
        if not rings:
            continue
        points = np.vstack(rings)
        result.append((feature["properties"]["country"], points))

    if not any(name == KAZAKHSTAN for name, _ in result):
        raise ValueError(f"в {STATES_PATH.name} нет контура Казахстана")
    return tuple(result)


def _distances(lon: np.ndarray, lat: np.ndarray) -> dict[str, np.ndarray]:
    """Расстояние до ближайшей вершины контура каждой страны, в градусах.

    Считается по вершинам, а не по сторонам: контур упрощён до 500 м, поэтому
    вершины стоят чаще, чем нужна точность отнесения участка длиной пять
    километров. Разница страны от страны при этом сохраняется.
    """
    out = {}
    for name, points in _states():
        best = np.full(lon.shape, np.inf)
        # Блоками по вершинам: полная матрица точки x вершины на большом слое
        # заняла бы гигабайты без всякой нужды.
        for start in range(0, points.shape[0], 4096):
            block = points[start : start + 4096]
            dx = lon[:, None] - block[None, :, 0]
            dy = lat[:, None] - block[None, :, 1]
            np.minimum(best, np.sqrt(dx * dx + dy * dy).min(axis=1), out=best)
        out[name] = best
    return out


def _inside(lon: np.ndarray, lat: np.ndarray, points_by_ring) -> np.ndarray:
    """Лучевой алгоритм: нечётное число пересечений — точка внутри контура."""
    result = np.zeros(lon.shape, dtype=bool)
    for ring in points_by_ring:
        x, y = ring[:, 0], ring[:, 1]
        ax, ay, bx, by = x[:-1], y[:-1], x[1:], y[1:]
        for index in range(ax.size):
            if ay[index] == by[index]:
                continue
            crosses = (ay[index] > lat) != (by[index] > lat)
            if not crosses.any():
                continue
            cut = ax[index] + (lat - ay[index]) * (bx[index] - ax[index]) / (
                by[index] - ay[index]
            )
            result ^= crosses & (lon < cut)
    return result


def attribute(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """Страна участка и признак уверенности отнесения.

    ДВА ПРАВИЛА, И ПОРЯДОК МЕЖДУ НИМИ ВАЖЕН.

    1. Если точка лежит ВНУТРИ контура страны — это её территория, и вопрос
       закрыт. Без этого правила точка глубоко внутри Казахстана отходила
       соседу: расстояние меряется до ГРАНИЦЫ, а у точки в середине страны
       собственная граница далеко, тогда как чужая может оказаться ближе.
       Проверено на плато Устюрт (43,63 с.ш., 53,76 в.д.) — оно уходило
       Туркменистану. В области интереса есть внутренние соры и озёра, дающие
       «урез» вдали от моря, поэтому случай не редкий.

    2. Если точка не внутри ничьей суши (а урез в море именно таков) — берётся
       ближайшая суша. Это правило устойчиво к отступлению моря: урез в тридцати
       километрах от берега Северного Култука всё равно ближе к казахстанской
       суше, чем к чьей-либо ещё.
    """
    lon = np.atleast_1d(np.asarray(lon, dtype=np.float64))
    lat = np.atleast_1d(np.asarray(lat, dtype=np.float64))

    names = [name for name, _ in _states()]
    rings_by_country = {name: _rings_of(name) for name in names}

    inside = {name: _inside(lon, lat, rings_by_country[name]) for name in names}
    distances = _distances(lon, lat)
    stacked = np.stack([distances[name] for name in names], axis=0)

    order = np.argsort(stacked, axis=0)
    nearest = np.array(names, dtype=object)[order[0]]

    if len(names) > 1:
        best = np.take_along_axis(stacked, order[:1], axis=0)[0]
        second = np.take_along_axis(stacked, order[1:2], axis=0)[0]
        confident = (second - best) > AMBIGUOUS_MARGIN_DEG
    else:
        confident = np.ones(lon.shape, dtype=bool)

    # Правило 1 перекрывает правило 2 и снимает всякую неуверенность: точка
    # внутри суши принадлежит ей, как бы близко ни проходила чужая граница.
    inside_count = np.sum([inside[name] for name in names], axis=0)
    for name in names:
        claim = inside[name] & (inside_count == 1)
        nearest = np.where(claim, name, nearest)
        confident = confident | claim

    # Внутри двух контуров сразу точка оказаться не должна; если это случилось,
    # контуры пересекаются, и отнесение честнее пометить неуверенным.
    confident = confident & (inside_count <= 1)

    return nearest, confident


@lru_cache(maxsize=8)
def _rings_of(country: str) -> tuple[np.ndarray, ...]:
    """Контуры одной страны. Кэшируется: иначе файл читается на каждый вызов."""
    document = json.loads(STATES_PATH.read_text(encoding="utf-8"))
    for feature in document["features"]:
        if feature["properties"]["country"] == country:
            return tuple(_rings(feature["geometry"]))
    return ()


def is_kazakhstan(lon, lat) -> tuple[np.ndarray, np.ndarray]:
    """Относится ли участок к Казахстану и уверенно ли."""
    nearest, confident = attribute(lon, lat)
    return nearest == KAZAKHSTAN, confident
